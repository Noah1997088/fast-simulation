#!/usr/bin/env python3
import rclpy, time
from rclpy.node import Node
from geometry_msgs.msg import Twist
from vision_msgs.msg import Detection2DArray

IMG_W = 640.0
CX = IMG_W / 2.0
BBOX_H_FULL = 300.0
BBOX_H_MIN = 60.0

class FollowPerson(Node):
    def __init__(self):
        super().__init__('follow_person')
        self.create_subscription(Detection2DArray, '/detections', self.cb, 10)
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.K_ANG = 1.5
        self.ANG_DB = 0.05
        self.V_MAX = 0.4
        self.W_MAX = 1.0
        self.LOST_T = 0.5
        self.last_t = None
        self.get_logger().info('follow_person ready')

    def cb(self, msg):
        now = time.time()
        best = None
        best_score = 0.0
        for d in msg.detections:
            for r in d.results:
                if r.hypothesis.class_id == '0' and r.hypothesis.score > best_score:
                    best_score = r.hypothesis.score
                    best = d
        tw = Twist()
        if best is None:
            if self.last_t and (now - self.last_t) > self.LOST_T:
                self.pub.publish(tw)
            self.get_logger().warn('no person, stop', throttle_duration_sec=1.0)
            return
        self.last_t = now
        bx = best.bbox.center.position.x
        bh = best.bbox.size_y
        err = (bx - CX) / CX
        if abs(err) < self.ANG_DB:
            err = 0.0
        wz = -self.K_ANG * err
        tw.angular.z = max(-self.W_MAX, min(self.W_MAX, wz))
        if bh >= BBOX_H_FULL:
            vx = 0.0
        else:
            vx = self.V_MAX * (bh - BBOX_H_MIN) / (BBOX_H_FULL - BBOX_H_MIN)
        tw.linear.x = max(0.0, min(self.V_MAX, vx))
        self.pub.publish(tw)
        self.get_logger().info(
            'bx=%.0f bh=%.0f err=%.2f v=%.2f w=%.2f' % (bx, bh, err, tw.linear.x, tw.angular.z),
            throttle_duration_sec=0.5)

def main():
    rclpy.init()
    rclpy.spin(FollowPerson())
    rclpy.shutdown()

if __name__ == '__main__':
    main()