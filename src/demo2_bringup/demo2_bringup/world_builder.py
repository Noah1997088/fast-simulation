"""Build the Gazebo Classic SDF world from scene.yaml."""

from xml.sax.saxutils import escape


def _num(value):
    return f"{float(value):.6g}"


def _vec(values):
    return " ".join(_num(value) for value in values)


def _material(rgba):
    color = _vec(rgba)
    return (
        "<material>"
        f"<ambient>{color}</ambient>"
        f"<diffuse>{color}</diffuse>"
        "<specular>0.2 0.2 0.2 1</specular>"
        "</material>"
    )


def _static_box(name, size, pose, rgba, collision=True):
    box = f"<box><size>{_vec(size)}</size></box>"
    collision_xml = f"<collision name='collision'><geometry>{box}</geometry></collision>" if collision else ""
    return (
        f"<model name='{escape(name)}'>"
        "<static>true</static>"
        f"<pose>{_vec(pose)}</pose>"
        "<link name='link'>"
        f"{collision_xml}"
        f"<visual name='visual'><geometry>{box}</geometry>{_material(rgba)}</visual>"
        "</link>"
        "</model>"
    )


def _wall(name, size, pose, rgba):
    box = f"<box><size>{_vec(size)}</size></box>"
    return (
        f"<model name='{escape(name)}'>"
        "<static>true</static>"
        f"<pose>{_vec(pose)}</pose>"
        "<link name='link'>"
        f"<collision name='collision'><geometry>{box}</geometry></collision>"
        f"<visual name='visual'><geometry>{box}</geometry>{_material(rgba)}</visual>"
        "</link>"
        "</model>"
    )


def _table(name, table):
    x = table["x"]
    y = table["y"]
    top_z = table["z"]
    size_x = table["size_x"]
    size_y = table["size_y"]
    top_thickness = table["top_thickness"]
    leg_size = table["leg_size"]
    leg_height = top_z - top_thickness
    inset = 0.06
    rgba = table["color"]

    parts = []
    top_pose = [0.0, 0.0, top_z - top_thickness / 2.0, 0.0, 0.0, 0.0]
    parts.append(
        "<collision name='top_collision'>"
        f"<pose>{_vec(top_pose)}</pose>"
        f"<geometry><box><size>{_vec([size_x, size_y, top_thickness])}</size></box></geometry>"
        "</collision>"
    )
    parts.append(
        "<visual name='top_visual'>"
        f"<pose>{_vec(top_pose)}</pose>"
        f"<geometry><box><size>{_vec([size_x, size_y, top_thickness])}</size></box></geometry>"
        f"{_material(rgba)}"
        "</visual>"
    )
    leg_pose_z = leg_height / 2.0
    for index, (dx, dy) in enumerate(
        [
            (-size_x / 2.0 + inset, -size_y / 2.0 + inset),
            (-size_x / 2.0 + inset, size_y / 2.0 - inset),
            (size_x / 2.0 - inset, -size_y / 2.0 + inset),
            (size_x / 2.0 - inset, size_y / 2.0 - inset),
        ]
    ):
        pose = [dx, dy, leg_pose_z, 0.0, 0.0, 0.0]
        size = [leg_size, leg_size, leg_height]
        parts.append(
            f"<collision name='leg_collision_{index}'>"
            f"<pose>{_vec(pose)}</pose>"
            f"<geometry><box><size>{_vec(size)}</size></box></geometry>"
            "</collision>"
        )
        parts.append(
            f"<visual name='leg_visual_{index}'>"
            f"<pose>{_vec(pose)}</pose>"
            f"<geometry><box><size>{_vec(size)}</size></box></geometry>"
            f"{_material(rgba)}"
            "</visual>"
        )

    return (
        f"<model name='{escape(name)}'>"
        "<static>true</static>"
        f"<pose>{_vec([x, y, 0.0, 0.0, 0.0, 0.0])}</pose>"
        "<link name='link'>"
        + "".join(parts)
        + "</link></model>"
    )


def _cylinder_object(obj):
    radius = obj["radius"]
    height = obj["height"]
    mass = obj["mass"]
    pose = obj["pose"]
    yaw = pose.get("yaw", 0.0)
    rgba = obj["rgba"]
    ixx = mass * (3.0 * radius * radius + height * height) / 12.0
    izz = 0.5 * mass * radius * radius
    return (
        f"<model name='{escape(obj['name'])}'>"
        f"<pose>{_vec([pose['x'], pose['y'], pose['z'], 0.0, 0.0, yaw])}</pose>"
        "<link name='link'>"
        "<inertial>"
        f"<mass>{_num(mass)}</mass>"
        "<inertia>"
        f"<ixx>{_num(ixx)}</ixx>"
        "<ixy>0</ixy>"
        "<ixz>0</ixz>"
        f"<iyy>{_num(ixx)}</iyy>"
        "<iyz>0</iyz>"
        f"<izz>{_num(izz)}</izz>"
        "</inertia>"
        "</inertial>"
        "<collision name='collision'>"
        f"<geometry><cylinder><radius>{_num(radius)}</radius><length>{_num(height)}</length></cylinder></geometry>"
        "<surface><friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction></surface>"
        "</collision>"
        "<visual name='visual'>"
        f"<geometry><cylinder><radius>{_num(radius)}</radius><length>{_num(height)}</length></cylinder></geometry>"
        f"{_material(rgba)}"
        "</visual>"
        "</link>"
        "</model>"
    )


def build_world(scene, world_name="demo2_world"):
    room = scene["room"]
    min_x = room["min_x"]
    max_x = room["max_x"]
    min_y = room["min_y"]
    max_y = room["max_y"]
    floor_thickness = room["floor_thickness"]
    wall_thickness = room["wall_thickness"]
    wall_height = room["wall_height"]
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    room_width = max_x - min_x
    room_depth = max_y - min_y

    models = []
    models.append(
        _static_box(
            "room_floor",
            [room_width, room_depth, floor_thickness],
            [center_x, center_y, -floor_thickness / 2.0, 0.0, 0.0, 0.0],
            room["floor_color"],
        )
    )
    models.append(
        _wall(
            "wall_south",
            [room_width + 2.0 * wall_thickness, wall_thickness, wall_height],
            [center_x, min_y - wall_thickness / 2.0, wall_height / 2.0, 0.0, 0.0, 0.0],
            room["wall_color"],
        )
    )
    models.append(
        _wall(
            "wall_north",
            [room_width + 2.0 * wall_thickness, wall_thickness, wall_height],
            [center_x, max_y + wall_thickness / 2.0, wall_height / 2.0, 0.0, 0.0, 0.0],
            room["wall_color"],
        )
    )
    models.append(
        _wall(
            "wall_west",
            [wall_thickness, room_depth, wall_height],
            [min_x - wall_thickness / 2.0, center_y, wall_height / 2.0, 0.0, 0.0, 0.0],
            room["wall_color"],
        )
    )
    models.append(
        _wall(
            "wall_east",
            [wall_thickness, room_depth, wall_height],
            [max_x + wall_thickness / 2.0, center_y, wall_height / 2.0, 0.0, 0.0, 0.0],
            room["wall_color"],
        )
    )

    for name, table in scene["tables"].items():
        models.append(_table(name, table))
    for obj in scene["objects"]["cups"] + scene["objects"]["plates"]:
        models.append(_cylinder_object(obj))

    return f"""<?xml version='1.0'?>
<sdf version='1.6'>
  <world name='{escape(world_name)}'>
    <include><uri>model://sun</uri></include>
    <plugin name='gazebo_ros_state' filename='libgazebo_ros_state.so'>
      <ros>
        <namespace>/</namespace>
      </ros>
    </plugin>
    <gravity>0 0 -9.8</gravity>
    <physics type='ode'>
      <max_step_size>0.001</max_step_size>
      <real_time_update_rate>1000</real_time_update_rate>
      <real_time_factor>1</real_time_factor>
      <ode>
        <solver><type>quick</type><iters>50</iters><sor>1.3</sor></solver>
        <constraints>
          <cfm>0.0</cfm>
          <erp>0.2</erp>
          <contact_max_correcting_vel>100</contact_max_correcting_vel>
          <contact_surface_layer>0.001</contact_surface_layer>
        </constraints>
      </ode>
    </physics>
    <scene>
      <ambient>0.55 0.55 0.55 1</ambient>
      <background>0.72 0.78 0.84 1</background>
      <shadows>true</shadows>
    </scene>
    <gui fullscreen='0'>
      <camera name='user_camera'>
        <pose>{_vec([center_x, center_y, 8.5, 0.0, 1.5707963, 0.0])}</pose>
      </camera>
    </gui>
    {''.join(models)}
  </world>
</sdf>
"""
