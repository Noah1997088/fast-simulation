#!/usr/bin/env python3
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from ultralytics import YOLO
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class YoloDetector(Node):
    def __init__(self):
        super().__init__("yolo_detector")
        self.declare_parameter("model", "/root/project/models/yolov8n.pt")
        self.declare_parameter("device", "0")
        self.declare_parameter("conf", 0.35)
        self.declare_parameter("target_class", 0)  # 0 = person, -1 = 全部类别

        model_path = self.get_parameter("model").value
        self.device = self.get_parameter("device").value
        self.conf = self.get_parameter("conf").value
        self.target_class = self.get_parameter("target_class").value

        self.model = YOLO(model_path)
        self.bridge = CvBridge()

        self.sub = self.create_subscription(Image, "/camera/image_raw", self.cb, 10)
        self.pub_det = self.create_publisher(Detection2DArray, "/detections", 10)
        self.pub_img = self.create_publisher(Image, "/yolo/debug_image", 10)

        self.frames = 0
        self.t0 = time.time()
        self.get_logger().info(
            f"YOLO ready: {model_path} device={self.device} conf={self.conf} "
            f"target_class={self.target_class}"
        )

    def cb(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        result = self.model.predict(
            frame, device=self.device, conf=self.conf, verbose=False
        )[0]

        out = Detection2DArray()
        out.header = msg.header
        vis = frame.copy()

        for box in result.boxes:
            cls_id = int(box.cls[0])
            if self.target_class >= 0 and cls_id != self.target_class:
                continue
            score = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]

            det = Detection2D()
            det.header = msg.header
            det.bbox.center.position.x = (x1 + x2) / 2.0
            det.bbox.center.position.y = (y1 + y2) / 2.0
            det.bbox.size_x = x2 - x1
            det.bbox.size_y = y2 - y1

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(cls_id)
            hyp.hypothesis.score = score
            det.results.append(hyp)
            out.detections.append(det)

            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(
                vis,
                f"{result.names[cls_id]} {score:.2f}",
                (int(x1), max(int(y1) - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

        self.pub_det.publish(out)
        self.pub_img.publish(self.bridge.cv2_to_imgmsg(vis, encoding="bgr8"))

        self.frames += 1
        if self.frames % 30 == 0:
            fps = self.frames / (time.time() - self.t0)
            self.get_logger().info(
                f"FPS={fps:.1f} detections={len(out.detections)}"
            )


def main():
    rclpy.init()
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
