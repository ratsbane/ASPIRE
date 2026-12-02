import math
# The memory-based reflex's first bench test (DINOBot-style, 2026-12-01).
#
# Each leg: the program surveys and names the block and its goal as the gate
# does, then puts the hand at the hover height over the block *deliberately
# off*: a few centimetres aside and turned, where the trained policies left it
# (gate 2700: closes 5-8 cm from the nearest block). From there the reflex
# takes over: the wrist image goes to the memory server (dino_server.py on
# Spark, franka_real.remote_query), which finds the block among the training
# legs' hover frames and answers with the hand's offset and yaw error; the hand
# moves there; repeat until the answer is under a centimetre or the iterations
# run out. Then one grasp attempt the program's way (approach, contact descent,
# close, lift), no shift search: the grasp measures the servo. The carry and
# the place are the program's; the survey that starts the next leg verifies.
#
# Result: per leg the perturbation, every servo step's answer, the final hand
# position against the survey's detection, and whether the jaws held the block.

SURVEY_Z = 0.33
HOVER_Z = 0.14
CARRY_Z = 0.22
TABLE_Z = 0.017
GRASP_OFFSET = 0.017
BLOCK_FLAT_M = 0.028
LYING_TOP_MAX = TABLE_Z + BLOCK_FLAT_M + 0.004
PRE_PLACE_ABOVE_M = 0.03
FLOOR_BELOW_M = 0.015
NEAR_FLOOR_M = 0.008
# set_gripper(0.25) closes empty jaws to a 0.248 reading (run 2762, four
# legs); the 28 mm block reads 0.35-0.37. Above 0.30 is a hold.
HELD_MIN = 0.30
HELD_MAX = 0.60
LONG_MOVE_STEPS = 900
VERIFY_M = 0.03
LOOK = [0.50, 0.00]
COLOURS = ["blue", "green", "red"]
TABLE_X = (0.38, 0.60)
TABLE_Y = (-0.28, 0.16)
BAND_X = (0.46, 0.57)
BAND_Y = (-0.21, 0.07)
GOAL_FROM_BLOCK_M = 0.10
GOAL_CLEAR_M = 0.11
GOAL_CLEAR_MIN_M = 0.09
GOAL_X = (0.42, 0.58)
GOAL_Y = (-0.24, 0.12)
PICK_X_MAX = 0.60
LEGS = 6
QUERY_URL = "http://spark:8768"
# The perturbation: where the policies were. Gate 2700's closes were 5-8 cm from
# the nearest block with a 44-degree median yaw error.
OFFSET_M = (0.04, 0.08)
YAW_OFF_DEG = (20.0, 60.0)
SERVO_STEPS = 5
# The wrist camera sits behind the TCP: at the hover it finds the block when
# the block is between 8 cm behind and 3.5 cm ahead of the TCP along the
# hand's x axis (gates 2780 and 2800: 38 first queries found it in that
# window, 16 of 17 misses had it 2.7-7.6 cm ahead). When the memory finds
# nothing, step SEARCH_SHIFT_M ahead and look again from the hover, where the
# memory is at its best; failing that, look from SEARCH_Z, where the view is
# 1.6 times as wide but the memory coarser; then give up. The looks have their
# own budget, SEARCH_MAX queries on top of SERVO_STEPS moves.
SEARCH_SHIFT_M = 0.06
SEARCH_Z = 0.22
SEARCH_MAX = 3
SERVO_DONE_M = 0.008
SERVO_DONE_DEG = 4.0
STEP_MAX_M = 0.10
TURN_MAX_DEG = 60.0
SEED = int(get_task_context().metadata.get("seed", 0))
RNG = [(SEED * 2654435761 + 12345) % 4294967296]
FAILED_MOVE = {"stage": None, "error": None}


def uniform(lo, hi):
    RNG[0] = (RNG[0] * 1664525 + 1013904223) % 4294967296
    return lo + (hi - lo) * RNG[0] / 4294967296.0


def fold(yaw):
    while yaw > math.pi:
        yaw -= 2.0 * math.pi
    while yaw <= -math.pi:
        yaw += 2.0 * math.pi
    return yaw


def fold90(d):
    while d > 90.0:
        d -= 180.0
    while d <= -90.0:
        d += 180.0
    return d


def box_yaw(geometry):
    matrix = geometry.pose.as_matrix()
    axis = 0 if geometry.extents[0] >= geometry.extents[1] else 1
    return math.atan2(float(matrix[1, axis]), float(matrix[0, axis]))


def down_quat(yaw_rad):
    return [0.0, math.cos(yaw_rad / 2.0), math.sin(yaw_rad / 2.0), 0.0]


def must(move_result, stage):
    if not move_result.ok and FAILED_MOVE["stage"] is None:
        FAILED_MOVE["stage"] = stage
        FAILED_MOVE["error"] = str(move_result.error.message)[:160]
    return move_result.ok


def survey(x, y):
    return move_to_pose({"position": [x, y, SURVEY_Z], "frame": "base",
                         "rpy_deg": [180.0, 0.0, 0.0]}, max_steps=LONG_MOVE_STEPS)


def has_depth(seg, depth):
    covered = depth[seg.mask]
    return int((covered > 0.1).sum()) >= 50


def blocks_in_view():
    out = []
    depth = get_observation().cameras["wrist"].depth_m
    for colour in COLOURS:
        found = segment_text("wrist", colour + " rectangular block")
        if not found.ok:
            continue
        for seg in found.segmentations[:8]:
            if float(seg.score) < 0.5 or not has_depth(seg, depth):
                continue
            g = estimate_geometry(mask_to_point_cloud(seg, "wrist", "base"))
            px, py, pz = (float(v) for v in g.pose.position)
            ext = [float(v) for v in g.extents]
            if max(ext) > 0.12:
                continue
            if not (TABLE_X[0] < px < TABLE_X[1] and TABLE_Y[0] < py < TABLE_Y[1]):
                continue
            if any(o[0] == colour and math.hypot(o[1] - px, o[2] - py) < 0.025 for o in out):
                continue
            base = box_yaw(g)
            yaw = min((fold(base), fold(base + math.pi)), key=abs)
            top = pz + ext[2] / 2.0
            out.append([colour, px, py, yaw, top])
    return out


def scan():
    if not must(survey(LOOK[0], LOOK[1]), "survey"):
        return None
    return blocks_in_view()


def hand():
    state = get_robot_state()
    p = state.end_effector_poses["primary"].position
    return [float(p[0]), float(p[1]), float(p[2])], float(state.gripper_positions["primary"])


def swing(x, y, z, quat):
    ik = solve_ik(Pose(position=[x, y, z], quaternion_wxyz=quat, frame="base"))
    if not ik.ok:
        return None
    here = get_robot_state().joint_positions["primary"]
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(ik.joint_positions, here)))


def pose(x, y, z, quat):
    """round_trip.pose: the hand turned 180 degrees about its axis when that is a much shorter way."""
    asked = swing(x, y, z, quat)
    if asked is None or asked > 2.0:
        turned = [-quat[3], quat[2], -quat[1], quat[0]]
        other = swing(x, y, z, turned)
        if other is not None and (asked is None or other < asked):
            quat = turned
    return {"position": [x, y, z], "frame": "base", "quaternion_wxyz": quat}


def random_goal(block, others):
    """A spot in the band at least GOAL_FROM_BLOCK_M from the block and GOAL_CLEAR_M from every
    other block. Three blocks spread over the band can leave no such spot (run 2806 stopped
    "no goal"): then a smaller clearance, then the whole table."""
    for clear, xs, ys in ((GOAL_CLEAR_M, BAND_X, BAND_Y), (GOAL_CLEAR_MIN_M, BAND_X, BAND_Y), (GOAL_CLEAR_MIN_M, GOAL_X, GOAL_Y)):
        for draw in range(400):
            x, y = uniform(xs[0], xs[1]), uniform(ys[0], ys[1])
            if math.hypot(x - block[0], y - block[1]) < GOAL_FROM_BLOCK_M:
                continue
            if any(math.hypot(x - o[1], y - o[2]) < clear for o in others):
                continue
            return [x, y]
    return None


def hand_yaw(x, y, z, yaw):
    """The yaw the hand takes at this pose: pose() may turn it 180 degrees."""
    q = pose(x, y, z, down_quat(yaw))["quaternion_wxyz"]
    return 2.0 * math.atan2(q[2], q[1])


def cm(p):
    return "(" + str(round(100 * p[0])) + ", " + str(round(100 * p[1])) + ")"


def servo(colour, x, y, yaw, leg):
    """From the hover at (x, y, yaw): ask the memory where the block is, move there, repeat."""
    steps = []
    search = 0           # 0: at the hover; 1: stepped ahead, the camera's blind side; 2: raised to SEARCH_Z
    moves = 0
    i = 0
    while moves < SERVO_STEPS and i < SERVO_STEPS + SEARCH_MAX:
        ans = franka_real.remote_query(url=QUERY_URL, payload={"colour": colour, "leg": leg["index"], "step": i})
        if not ans.ok:
            # run 2824 leg 4: one connection timeout the server never saw ended the run; ask once more
            steps.append({"step": i, "error": str(ans.error.message)[:120], "retried": True})
            ans = franka_real.remote_query(url=QUERY_URL, payload={"colour": colour, "leg": leg["index"], "step": i, "retry": 1})
        i += 1
        if not ans.ok:
            steps.append({"step": i - 1, "error": str(ans.error.message)[:120]})
            return x, y, yaw, steps, "query failed"
        d = ans.diagnostics
        rec = {"step": i - 1, "found": bool(d.get("found")), "n": d.get("n"), "mem_leg": d.get("mem_leg"), "by": d.get("by"),
               "server_s": d.get("server_s"), "query_s": d.get("query_s"), "search": search, "raised": search == 2}
        if not d.get("found"):
            steps.append(rec)
            if search == 0:
                # most likely ahead of the hand, where the camera does not look: step ahead at the hover
                search = 1
                ahead = hand_yaw(x, y, HOVER_Z, yaw)
                x = max(TABLE_X[0], min(PICK_X_MAX, x + SEARCH_SHIFT_M * math.cos(ahead)))
                y = max(TABLE_Y[0], min(TABLE_Y[1], y + SEARCH_SHIFT_M * math.sin(ahead)))
                if not must(move_to_pose(pose(x, y, HOVER_Z, down_quat(yaw)), max_steps=LONG_MOVE_STEPS), "search_ahead"):
                    return x, y, yaw, steps, "servo move failed"
                continue
            if search == 1:
                # look from higher up, where the view is wider
                search = 2
                if not must(move_to_pose(pose(x, y, SEARCH_Z, down_quat(yaw)), max_steps=LONG_MOVE_STEPS), "raise"):
                    return x, y, yaw, steps, "servo move failed"
                continue
            return x, y, yaw, steps, "not found"
        dx, dy = float(d["dx"]), float(d["dy"])
        dyaw = d.get("dyaw_deg")
        dyaw = 0.0 if dyaw is None else max(-TURN_MAX_DEG, min(TURN_MAX_DEG, float(dyaw)))
        dist = math.hypot(dx, dy)
        rec.update({"dx_cm": round(100 * dx, 1), "dy_cm": round(100 * dy, 1), "dyaw_deg": round(dyaw, 1), "pixel": d.get("pixel")})
        steps.append(rec)
        if dist < SERVO_DONE_M and abs(dyaw) < SERVO_DONE_DEG:
            return x, y, yaw, steps, "converged"
        if dist > STEP_MAX_M:
            dx, dy = dx * STEP_MAX_M / dist, dy * STEP_MAX_M / dist
        x, y = x + dx, y + dy
        yaw = fold(yaw + math.radians(dyaw))
        x = max(TABLE_X[0], min(PICK_X_MAX, x))
        y = max(TABLE_Y[0], min(TABLE_Y[1], y))
        if not must(move_to_pose(pose(x, y, HOVER_Z, down_quat(yaw)), max_steps=LONG_MOVE_STEPS), "servo"):
            return x, y, yaw, steps, "servo move failed"
        moves += 1
        search = 0
    if search == 2:
        # the last query was from the raised look: finish at the hover
        if not must(move_to_pose(pose(x, y, HOVER_Z, down_quat(yaw)), max_steps=LONG_MOVE_STEPS), "servo"):
            return x, y, yaw, steps, "servo move failed"
    return x, y, yaw, steps, "steps exhausted"


def grasp(x, y, yaw, top):
    """One attempt the program's way: approach, contact descent, close, lift. Returns (held, stop, z)."""
    quat = down_quat(yaw)
    top = min(top, LYING_TOP_MAX)
    grasp_z = max(top - GRASP_OFFSET, TABLE_Z + 0.008)
    open_gripper()
    if not must(move_to_pose(pose(x, y, grasp_z + PRE_PLACE_ABOVE_M, quat), max_steps=LONG_MOVE_STEPS), "approach"):
        return None, "approach failed", None
    reach = franka_real.descend_to_contact(floor_z=grasp_z)
    if not must(reach, "descend"):
        return None, "descend failed", None
    stop = reach.diagnostics["stop"]
    contact_z = reach.diagnostics["contact_z"]
    if stop == "contact" and contact_z is not None and contact_z - grasp_z < NEAR_FLOOR_M:
        stop = "floor"
    if stop != "floor":
        # a pad stands on the block: the alignment was off along the fingers
        must(move_to_pose(pose(x, y, HOVER_Z, quat), max_steps=LONG_MOVE_STEPS), "retreat")
        return 0.0, stop, contact_z
    set_gripper(0.25)
    held = float(get_robot_state().gripper_positions["primary"])
    if not must(move_to_pose(pose(x, y, CARRY_Z, quat), max_steps=LONG_MOVE_STEPS), "lift"):
        return held, "lift failed", contact_z
    held_up = float(get_robot_state().gripper_positions["primary"])
    return held_up, "floor", contact_z


def place(x, y, yaw, top):
    """round_trip's place: pre-place above the expected contact, contact descent, release, retreat."""
    quat = down_quat(yaw)
    expect_z = TABLE_Z + (BLOCK_FLAT_M - GRASP_OFFSET)
    if not must(move_to_pose(pose(x, y, CARRY_Z, quat), max_steps=LONG_MOVE_STEPS), "carry"):
        return False
    if not must(move_to_pose(pose(x, y, expect_z + PRE_PLACE_ABOVE_M, quat), max_steps=LONG_MOVE_STEPS), "pre_place"):
        return False
    franka_real.descend_to_contact(floor_z=max(expect_z - FLOOR_BELOW_M, 0.004))
    open_gripper()
    return must(move_to_pose(pose(x, y, HOVER_Z, quat), max_steps=LONG_MOVE_STEPS), "retreat")


go_home()
legs = []
stop = None
blocks = scan()
colour_index = SEED % 3
for leg_index in range(LEGS):
    if blocks is None:
        stop = "survey"
        break
    # the block: the run's colour if seen, else the next colour that is
    chosen = None
    for k in range(3):
        colour = COLOURS[(colour_index + k) % 3]
        cands = [b for b in blocks if b[0] == colour]
        if cands:
            chosen = cands[0]
            break
    if chosen is None:
        stop = "block not found"
        break
    colour, bx, by, byaw, btop = chosen
    others = [b for b in blocks if b is not chosen]
    goal = random_goal([bx, by], others)
    if goal is None:
        stop = "no goal"
        break
    instruction = "carry the " + colour + " rectangular block from " + cm([bx, by]) + " to " + cm(goal)
    # the perturbation
    r = uniform(OFFSET_M[0], OFFSET_M[1])
    th = uniform(-math.pi, math.pi)
    dyaw0 = uniform(YAW_OFF_DEG[0], YAW_OFF_DEG[1]) * (1.0 if uniform(0.0, 1.0) < 0.5 else -1.0)
    x0 = max(TABLE_X[0], min(PICK_X_MAX, bx + r * math.cos(th)))
    y0 = max(TABLE_Y[0], min(TABLE_Y[1], by + r * math.sin(th)))
    yaw0 = fold(byaw + math.radians(dyaw0))
    leg = {"index": leg_index, "instruction": instruction, "colour": colour,
           "from": [round(bx, 4), round(by, 4)], "block_yaw_deg": round(math.degrees(byaw), 1),
           "to": [round(goal[0], 4), round(goal[1], 4)],
           "perturb_cm": round(100 * math.hypot(x0 - bx, y0 - by), 1), "perturb_yaw_deg": round(dyaw0, 1),
           "start": [round(x0, 4), round(y0, 4)]}
    franka_real.announce("leg " + str(leg_index + 1) + "/" + str(LEGS) + ": " + instruction
                         + "; the reflex starts " + str(leg["perturb_cm"]) + " cm and " + str(leg["perturb_yaw_deg"]) + " deg off")
    open_gripper()
    if not must(move_to_pose(pose(bx, by, SURVEY_Z, down_quat(0.0)), max_steps=LONG_MOVE_STEPS), "over_block"):
        stop = "leg start"
        legs.append(leg)
        break
    if not must(move_to_pose(pose(x0, y0, HOVER_Z, down_quat(yaw0)), max_steps=LONG_MOVE_STEPS), "perturbed_hover"):
        stop = "leg start"
        legs.append(leg)
        break
    x, y, yaw, steps, outcome = servo(colour, x0, y0, yaw0, leg)
    leg["servo"] = steps
    leg["servo_outcome"] = outcome
    leg["servo_steps"] = len(steps)
    leg["end"] = [round(x, 4), round(y, 4)]
    leg["end_error_cm"] = round(100 * math.hypot(x - bx, y - by), 1)
    leg["end_yaw_error_deg"] = round(fold90(math.degrees(yaw - byaw)), 1)
    franka_real.announce("leg " + str(leg_index + 1) + ": servo " + outcome + " after " + str(len(steps)) + " steps, "
                         + str(leg["end_error_cm"]) + " cm and " + str(leg["end_yaw_error_deg"]) + " deg from the survey's block")
    if outcome in ("query failed", "servo move failed"):
        stop = outcome
        legs.append(leg)
        break
    held, gstop, contact_z = grasp(x, y, yaw, btop)
    leg["grasp_stop"] = gstop
    leg["contact_z"] = contact_z
    leg["held"] = None if held is None else round(held, 3)
    leg["grasped"] = held is not None and HELD_MIN <= held <= HELD_MAX
    if held is None:
        stop = gstop
        legs.append(leg)
        break
    if not leg["grasped"]:
        leg["status"] = "no grasp"
        legs.append(leg)
        open_gripper()
        go_home()
        blocks = scan()
        continue
    placed = place(goal[0], goal[1], yaw, btop)
    open_gripper()
    go_home()
    blocks = scan()
    landed = None
    if blocks is not None:
        for b in blocks:
            if b[0] == colour:
                d = math.hypot(b[1] - goal[0], b[2] - goal[1])
                if landed is None or d < landed:
                    landed = d
    leg["error_m"] = None if landed is None else round(landed, 4)
    leg["status"] = "verified" if (placed and landed is not None and landed < VERIFY_M) else "not_verified"
    legs.append(leg)
    if not placed:
        stop = "place failed"
        break

open_gripper()
go_home()
grasped = sum(1 for leg in legs if leg.get("grasped"))
verified = sum(1 for leg in legs if leg.get("status") == "verified")
converged = sum(1 for leg in legs if leg.get("servo_outcome") == "converged")
result = {
    "ok": verified == LEGS,
    "producer": "dino_reflex",
    "legs": legs,
    "grasped": grasped,
    "verified": verified,
    "carried": verified,
    "converged": converged,
    "stop": stop,
    "failed_move": FAILED_MOVE,
}
