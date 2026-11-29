import math

# A self-resetting practice stage: carry one known block from A to B by
# contact, verify, then carry it back. Each leg is one pick (survey, localize,
# hover, descend, close, lift) and one place (pre-place above the expected
# contact, descend_to_contact, release, retreat, re-localize). The block is
# blue, lying flat on the sorted row; B is the bare patch between the row and
# the standing lime block that touch_table.py validated. Legs alternate so
# the scene ends where it began and the next run needs no human reset.

TABLE_Z = 0.017
GRASP_OFFSET = 0.017
BLOCK_LONG_M = 0.055
BLOCK_FLAT_M = 0.028
PRE_PLACE_ABOVE_M = 0.03
FLOOR_BELOW_M = 0.015
NEAR_FLOOR_M = 0.008   # a contact this close above the grasp floor is the table under the pads, not the block
CARRY_Z = 0.22
SAFE_Z = 0.14
SURVEY_Z = 0.33
LONG_MOVE_STEPS = 900   # a lift from the spare spot once planned past 600 (run 0134)
NEAR_M = 0.07
NADIR_M = 0.04   # farther than this from the survey spot, look again from above the block
VERIFY_M = 0.03
VERIFY_LOOK_M = 0.20  # how far from the target the verify will accept the block as read
DROPPED_M = 0.05      # seen farther than this from the release point: it left the jaws, not an eye error
LYING_TOP_MAX = TABLE_Z + BLOCK_FLAT_M + 0.004  # a lying block tops out here; a higher reading is bleed
RELOOK_TRUST_M = 0.015  # a hover re-look that moves the block farther than this from the survey's reading,
                        # and then a pad still lands on it, is distrusted (run 0315: 3 cm, twelve times)
HELD_MIN = 0.08        # gripper fraction below which the close met air
HELD_SQUARE = 0.30     # narrower than this on a 28 mm block (~0.36): the pads are on a corner
LENGTHWISE_HELD = 0.55  # a 28 mm block holds at ~0.36; across its 56 mm length at ~0.74
FINGER_HALF_OPEN_M = 0.040   # the fingers descend open: 80 mm between pads
MAX_APPROACHES = 12          # grasp attempts per pick, re-looks included
CAMERA_OFFSET = (-0.0595, -0.0087)  # the wrist camera's origin from the TCP, in the hand's x, y
CAMERA_HALF_M = 0.021        # the D405 housing is 42 mm square
CAMERA_CLEAR_M = 0.0         # the camera's footprint must not overlap another block's
# The hand body is wide only at two points, in line with the jaws' travel, and
# narrow otherwise (Doug, 2026-11-25). Run 1251: a policy run had left the soup
# can beside blue, and the descent to the pick put the wrist into it (reflex at
# z 0.068). Tall non-block things are kept this far from those two points, and
# the grasp turns 90 degrees to point them away when it must. Doug measured:
# 10.5 cm from the wrist's centre to each wide point, 3.5 cm half-width across,
# the underside about 5 cm above the fingertips. At a pick the fingertips are
# near the table, so the can, the plush toys and the cylinder all reach it;
# a lying block (2.8 cm) passes under. Every tracked non-block thing counts.
HAND_HALF_LONG_M = 0.105
HAND_HALF_WIDE_M = 0.035
HAND_CLEAR_M = 0.01
FINGER_PAD_HALF_M = 0.008
NEIGHBOUR_CLEAR_M = 0.004  # a neighbour 9 cm off-nadir reads ~2.5 cm toward the camera; the
                            # contact approach catches a pad on it and retries shifted (run 0101)

# The colour and the spots vary by run seed, for a dataset that is not one
# block on one pair of spots (Doug, 2026-11-17 evening).
SEED = int(get_task_context().metadata.get("seed", 0))
COLOURS = ["blue", "green", "red"]
COLOUR = COLOURS[SEED % 3]   # the first choice; a colour the looks cannot find yields to the next
JITTER_M = 0.02
FIRST_LOOKS = [[0.50, 0.00], [0.50, -0.12], [0.50, 0.12], [0.55, -0.22],
               [0.45, -0.26]]  # the row, the far spot, the near side, the spares, red's corner
BASKET_Y = 0.12  # the basket stands beyond this on the positive side (its blue block read at y 0.17 after a bump); nothing seen there is a task block
FIRST_NEAR_M = 0.15
A = [0.53 + JITTER_M * ((SEED // 3) % 3 - 1), 0.00 + JITTER_M * ((SEED // 9) % 3 - 1)]
B = [0.53 + JITTER_M * ((SEED // 27) % 3 - 1), -0.15 + JITTER_M * ((SEED // 3) % 3 - 1)]
C = [0.57, -0.07]     # the spare spots, when A or B has a block in it: the front of the table
D = [0.57, 0.06]      # (the old (0.42, -0.12) had no IK for the retreat or the survey, run 0155;
E = [0.48, -0.22]     # with three colours in play two spares were not enough, run 0159;
F = [0.47, -0.10]     # with four blocks (two greens) C and D full ruled out A and B by
G = [0.47, 0.08]      # clearance and E held the block itself, run 0321: the table's middle
                      # at x 0.60 the grasp search's shifts reached x 0.627 with the fingers open
                      # and twice pushed the red block off the front edge, runs 0221 and 0224)
PICK_X_MAX = 0.60     # no grasp attempt is centred beyond this: the front edge is near
REACH_X_MIN = 0.40    # nearer the base the hand cannot get down to the table (calibration 0358: probes at
                      # x 0.36 and nearer refused; 0.38 is the margin, the working band starts at 0.40)
TARGET_CLEAR_M = 0.07  # another block this close to a spot makes it unusable
REHOME_M = 0.08   # found farther than this from A: the first carry takes it home
ROUND_TRIPS = 3

# The varied-data campaign (2026-11-24, CAP_HARNESS_SPOT_MODE=random): each
# leg's goal is drawn across the working band instead of alternating A and B.
# SmolVLA trained on A<->B legs learned to return to remembered spots and not
# to look for the block (gates 610-740: 2 legs in 28). The table now also holds
# things that are not the carried block: a blue cylinder and a blue semicircle
# block ("blue block" matched both at ~0.9; "blue rectangular block" matched
# only the block, 0.94, run 9702), two plush toys and a can. Those are kept
# clear of, not carried.
VARIED = get_task_context().metadata.get("spot_mode") == "random"
# The other things stay on the table in either mode, so the blocks are always
# "rectangular block" and goals always keep clear of the rest: in fixed mode
# "red block" matched the red prism, carried and dropped it (gate 1200, run
# 1205, 2026-11-25).
CLUTTERED = True
NOUN = "rectangular block" if CLUTTERED else "block"

# The hybrid diagnostic (Doug, 2026-11-27; CAP_HARNESS_HYBRID). SmolVLA reaches
# the named block but misses the last centimetre (gates 1200-1260: closes 1.4-3.2
# cm to one side, or a ~20 N press into the table), so the gates never see it
# carry or place. "reach": the policy drives each leg from the hover until its
# first close (or until the hand is down at grasp height), then this program's
# grasp takes over and does the rest. "reach_place": the same, and after the
# program's grasp the policy carries and places, and this program verifies.
# Unset: the program alone, as always.
HYBRID = get_task_context().metadata.get("hybrid") or None
HYBRID_STEPS = int(get_task_context().metadata.get("policy_steps") or 10)  # 0.5 s: catch the close before a press
HYBRID_REACH_S = 30.0
HYBRID_PLACE_S = 40.0
HYBRID_CLOSING = 0.9      # gripper below this fraction of open: the policy is closing
HYBRID_DOWN_Z = 0.045     # hand this low near a block: a close or a press is next
HYBRID_HELD_MAX = 0.60    # learned_legs.py's: above this after holding is a release
# The policy may open the jaws only with the hand this low (base z; the table
# is at ~0.017 and a held block's centre at ~0.035). Above it an opening is held
# back: v3 let go 45 cm up and threw green off the bench (4954, 2026-11-27).
HYBRID_RELEASE_MAX_Z = 0.08
BAND_X = (0.46, 0.57)        # inside REACH_X_MIN and PICK_X_MAX with room for the grasp search's shifts
BAND_Y = (-0.21, 0.07)       # E's and G's y, the band's known-reachable edges
GOAL_FROM_BLOCK_M = 0.10     # a goal at least this far from where the block is: a carry, not a nudge
# A random goal keeps this far from every other block (from its edge for the
# non-block objects). TARGET_CLEAR_M (7 cm) leaves room to put a block down but
# not to pick it up again: an open pad lands ~5 cm out, and with per-leg
# colours (all three blocks moving) neighbours ended 7 cm apart and the pads
# landed on them (runs 1083, 1084: contact at 4.6 cm, a dozen tries). 11 cm is
# a pad and a centimetre clear of a neighbour lying either way.
GOAL_CLEAR_M = 0.11
GOAL_TRIES = 400             # cheap; 60 found nothing on a crowded table (run 0801) where pockets were free
OBSTACLE_PROMPTS = ["stuffed animal", "can", "cylinder", "semicircle block"]  # not "toy": it matched every block too
OBSTACLE_SCORE = 0.6
OBSTACLE_MAX_M = 0.30        # larger than this is a merged blob or the table itself
RNG = [(SEED * 2654435761 + 12345) % 4294967296]


def uniform(lo, hi):
    """A deterministic draw from the run's seed (a linear congruential generator:
    programs may import only math)."""
    RNG[0] = (RNG[0] * 1664525 + 1013904223) % 4294967296
    return lo + (hi - lo) * RNG[0] / 4294967296.0

FAILED_MOVE = {"stage": None, "error": None, "set_down": False}


def must(move_result, stage):
    if not move_result.ok and FAILED_MOVE["stage"] is None:
        FAILED_MOVE["stage"] = stage
        FAILED_MOVE["error"] = str(move_result.error.message)[:160]
    return move_result.ok


def down_quat(yaw_rad):
    return [0.0, math.cos(yaw_rad / 2.0), math.sin(yaw_rad / 2.0), 0.0]


def box_yaw(geometry):
    matrix = geometry.pose.as_matrix()
    axis = 0 if geometry.extents[0] >= geometry.extents[1] else 1
    return math.atan2(float(matrix[1, axis]), float(matrix[0, axis]))


def survey(x, y):
    return move_to_pose({"position": [x, y, SURVEY_Z], "frame": "base",
                         "rpy_deg": [180.0, 0.0, 0.0]}, max_steps=LONG_MOVE_STEPS)


def has_depth(seg, depth):
    """Whether a mask covers enough valid depth to back-project.

    mask_to_point_cloud raises on a mask with no valid depth, and a sandboxed
    program cannot catch that (runs 0040, 0169); a confident mask at the
    image's edge or over a depth hole is such a mask.

    A mask against the image's left edge is refused too: it is a block the
    frame cuts off, so its centre is wrong, and that band is where the
    D435's stereo depth is junk. An 18 px strip there passed the count,
    back-projected to 37 points with no finite box, and estimate_geometry
    ended the run (1894; 16 of 4044 masks in seeds 1850-1899 touched it).
    """
    if float(seg.box_xyxy[0]) <= 1.0:
        return False
    covered = depth[seg.mask]
    return int((covered > 0.1).sum()) >= 50


STANDING_FOOTPRINT_MAX = 0.052  # a block on end is 28 mm square; bleed widens it, never to a block's length


def is_standing(top, footprint):
    """On end (top ~0.072, ~28 mm square) or lying (top ~0.045, its length showing).

    A high top alone is not enough: with the leveling finding no table plane
    a lying green read 0.062 high with a 62 mm footprint (run 0349) and the
    pads closed on air at a standing block's mid-height, twelve times.
    """
    if top > 0.06:
        return footprint < STANDING_FOOTPRINT_MAX
    if top < 0.05:
        return False
    return footprint < 0.045


def see_lying(near, radius):
    """The best-scoring lying block of the colour within reach of `near`.

    localize_object hands back the one best mask, which for "green block" is
    the standing lime block as often as the row's green (run 0166 chased
    it to the table's edge and the workspace guard said no). Standing blocks
    are never carried: too tall for the camera, and not the task.
    """
    found = segment_text("wrist", COLOUR + " " + NOUN)
    if not found.ok:
        return None
    depth = get_observation().cameras["wrist"].depth_m
    best = None
    for seg in found.segmentations[:8]:
        if float(seg.score) < 0.5 or not has_depth(seg, depth):
            continue
        geometry = estimate_geometry(mask_to_point_cloud(seg, "wrist", "base"))
        px, py = float(geometry.pose.position[0]), float(geometry.pose.position[1])
        extents = [float(v) for v in geometry.extents]
        top = float(geometry.pose.position[2]) + extents[2] / 2.0
        if max(extents) > 0.12:
            continue  # merged blobs
        # A block on end tops at ~0.072 and shows a ~28 mm square footprint;
        # lying it tops at ~0.045 (bleed can read 0.05) and shows its length.
        # A shrunken mask of a lying block reads a small footprint too (run
        # 0291: the fingers then closed 1 cm above it, eleven times), so the
        # footprint only decides when the top is between the two heights.
        standing = is_standing(top, max(extents[0], extents[1]))
        if not (math.hypot(px, py) > REACH_X_MIN and px < 0.62 and -0.31 < py < BASKET_Y):
            continue  # beyond where the hand can work above it (the box is 0.33; a lift at 0.334 was refused),
            # nearer the base than the hand can get down (calibration 0358: probes at x 0.30-0.36
            # refused, the red marooned at 0.34), or in the basket (run 0219 reached for a blue
            # block seen standing in it). The near limit is a distance from the base, not an x:
            # 0358 probed only near y 0, and IK reaches x 0.30 at y -0.22 (2026-11-28); green
            # at (0.37, -0.22), 0.43 from the base, was refused by an x limit (run 2111)
        if standing and abs(py) > 0.27:
            continue  # a standing block at the table's edge is the lime's corner, not the task (run 0166)
        if math.hypot(px - near[0], py - near[1]) > radius:
            continue
        # Lying first; a standing one of the colour is still carried (blue
        # once slipped from the jaws and landed on end mid-table, run 0189,
        # and the lying-only rule then called it lost). The fingers close
        # across its 28 mm at mid-height; the camera clears its top by 3 cm.
        # Then the one nearest `near`, not the best-scoring: with two green
        # blocks on the table the verify look at the placed one chose the
        # other, 15 cm away, and called the placement a drop (run 0313).
        rank = (0 if standing else 1, -math.hypot(px - near[0], py - near[1]))
        if best is None or rank > best[1]:
            best = (geometry, rank)
    return None if best is None else best[0]


def find(near, radius=NEAR_M):
    if not must(survey(near[0], near[1]), "survey"):
        return None
    geometry = see_lying(near, radius)
    if geometry is None:
        return None
    px, py, pz = (float(v) for v in geometry.pose.position)
    if math.hypot(px - near[0], py - near[1]) > NADIR_M:
        # A block well off the survey's nadir reads worse (silhouette bleed,
        # and a loose camera's tilt costs more at the edge of the image):
        # look again from straight above it before trusting the position
        # (run 0061: an air close on a block read 9 cm off-nadir at the
        # table's edge).
        if not must(survey(px, py), "survey"):
            return None
        again = see_lying([px, py], 0.06)
        if again is not None:
            geometry = again
            px, py, pz = (float(v) for v in geometry.pose.position)
    extents = [float(v) for v in geometry.extents]
    return {"x": px, "y": py, "top": pz + extents[2] / 2.0,
            "footprint": max(extents[0], extents[1]),
            "standing": is_standing(pz + extents[2] / 2.0, max(extents[0], extents[1])),
            "geometry": geometry}


def neighbours(block):
    """Every other block instance in the survey view, as oriented rectangles:
    (x, y, yaw of the long axis, half length, half width)."""
    found = segment_text("wrist", "block")
    if not found.ok:
        return []
    depth = get_observation().cameras["wrist"].depth_m
    out = []
    for seg in found.segmentations[:12]:
        if float(seg.score) < 0.3 or not has_depth(seg, depth):
            continue  # a mask with no valid depth cannot be back-projected
        geometry = estimate_geometry(mask_to_point_cloud(seg, "wrist", "base"))
        px, py = float(geometry.pose.position[0]), float(geometry.pose.position[1])
        extents = [float(v) for v in geometry.extents]
        if max(extents) > 0.10:
            continue
        # Silhouette bleed inflates a nadir footprint (a 55 x 28 block read
        # 62-67 mm long and wider than it is); every block on this bench is
        # the same size, so the footprint is capped at what the block can be.
        long_half = min(max(extents[0], extents[1]) / 2.0, BLOCK_LONG_M / 2.0)
        short_half = min(min(extents[0], extents[1]) / 2.0, BLOCK_FLAT_M / 2.0)
        oyaw = box_yaw(geometry)
        # The block itself, seen again: an instance whose footprint contains
        # the block's centre. (A plain 2 cm radius missed a re-detection 2.2 cm
        # off and "blocked" the pick with the block, run 0109. A touching
        # neighbour's centre is at least a width away, outside its own box.)
        dx, dy = block["x"] - px, block["y"] - py
        along = dx * math.cos(oyaw) + dy * math.sin(oyaw)
        across = -dx * math.sin(oyaw) + dy * math.cos(oyaw)
        if abs(along) < long_half + 0.005 and abs(across) < short_half + 0.005:
            continue
        if math.hypot(dx, dy) < 0.025:
            continue  # a re-detection of the block 1.9 cm off (run 0193); a touching neighbour's centre is 2.8 cm away
        # Standing blocks matter to the camera (55 mm tall against a camera
        # underside ~50 mm above the pads, measured 2026-11-17); lying ones
        # (28 mm) pass 29 mm under it.
        top = float(geometry.pose.position[2]) + extents[2] / 2.0
        out.append((px, py, oyaw, long_half, short_half,
                    is_standing(top, max(extents[0], extents[1]))))
    return out


def finger_axis(yaw):
    # down_quat(yaw) points the hand's x axis along `yaw`; the Franka Hand's
    # fingers travel along the hand's y axis, i.e. along yaw - 90 degrees.
    # (Checked 2026-11-17 against the hold width: 59 mm, the block's length,
    # after a day of "closing across the short axis" with 12 mm of margin.)
    return yaw - math.pi / 2.0


def fold(yaw):
    while yaw > math.pi:
        yaw -= 2.0 * math.pi
    while yaw <= -math.pi:
        yaw += 2.0 * math.pi
    return yaw


def camera_clearance(block, yaw, others):
    """Distance from the wrist camera's footprint to the nearest other block.

    The camera hangs CAMERA_OFFSET from the fingertips along the hand's x
    axis (which down_quat(yaw) points along `yaw`); it is part of the hand's
    footprint. Run 0114's seven failed attempts at one pick were the camera
    body landing on blue's end and on green, never the fingers: contact
    whenever its footprint overlapped a block, floor whenever it cleared.
    """
    cx = block["x"] + CAMERA_OFFSET[0] * math.cos(yaw) - CAMERA_OFFSET[1] * math.sin(yaw)
    cy = block["y"] + CAMERA_OFFSET[0] * math.sin(yaw) + CAMERA_OFFSET[1] * math.cos(yaw)
    nearest = 1.0
    for ox, oy, oyaw, long_half, short_half, tall in others:
        if not tall:
            continue
        dx, dy = cx - ox, cy - oy
        along = abs(dx * math.cos(oyaw) + dy * math.sin(oyaw)) - long_half
        across = abs(-dx * math.sin(oyaw) + dy * math.cos(oyaw)) - short_half
        nearest = min(nearest, max(along, across) - CAMERA_HALF_M)
    return nearest


JOINT_LOWER = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
JOINT_UPPER = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]
LIMIT_MARGIN_RAD = 0.3


def joint_margin(x, y, z, yaw):
    """How far the IK solution for this hand pose stays from every joint limit."""
    ik = solve_ik(Pose([x, y, z], down_quat(yaw), "base"))
    if not ik.ok:
        return -1.0
    q = [float(v) for v in ik.joint_positions]
    return min(min(q[i] - JOINT_LOWER[i], JOINT_UPPER[i] - q[i]) for i in range(7))


NEXT_SLOT = [None]  # where this leg will place: set by the leg loop before the yaw is chosen


def yaw_margin(block, yaw):
    """The least joint margin over the pick hover, the place height at A, B
    and C, and the carry and place heights at this leg's slot. Run 0355
    checked A, B and C only, carried to E with the wrist 0.05 rad from its
    stop, and the descent to the pre-place pose was planned through the
    other branch, out of the box. Checking every spot instead refused a
    grasp for a spot the leg was not going to (run 0367, margin 0.22 at
    some far spot, the block bound for B)."""
    margin = joint_margin(block["x"], block["y"], SAFE_Z, yaw)
    for spot in (A, B, C):
        margin = min(margin, joint_margin(spot[0], spot[1], 0.06, yaw))
    slot = NEXT_SLOT[0]
    if slot is not None:
        margin = min(margin, joint_margin(slot[0], slot[1], 0.06, yaw),
                     joint_margin(slot[0], slot[1], CARRY_Z, yaw))
    return margin


def grasp_yaw(block, others):
    """Fingers across the block's 28 mm width, by a yaw the arm can hold.

    The gripper is symmetric, so yaw and yaw + 180 are the same grasp for
    the fingers but not for the arm or the camera. Of the two: a yaw whose
    IK at the pick hover or at either place spot winds a joint to within
    0.3 rad of its limit is out (run 0129: the base joint at -2.88 rad,
    one degree from its stop, and the motion generator stalled on the
    pre-place); then the camera footprint farther from every other block;
    then the shorter wrist turn.
    """
    base = box_yaw(block["geometry"])  # the long axis; fingers travel at yaw - 90, across the width
    options = []
    for candidate in (fold(base), fold(base + math.pi)):
        margin = yaw_margin(block, candidate)
        options.append((margin >= LIMIT_MARGIN_RAD,
                        round(camera_clearance(block, candidate, others), 3),
                        -abs(candidate), candidate, round(margin, 3)))
    options.sort(reverse=True)
    return options[0][3], options[0][1], options[0][4]


TALL = [[]]  # tall non-block things near this leg's pick, (x, y, half size): set by the leg loop


def hand_clearance(block, yaw):
    """Distance from the hand body's footprint, a rectangle long along the
    jaw axis, to the edge of the nearest tall non-block thing."""
    axis = finger_axis(yaw)
    nearest = 1.0
    for ox, oy, half in TALL[0]:
        dx, dy = ox - block["x"], oy - block["y"]
        along = abs(dx * math.cos(axis) + dy * math.sin(axis)) - HAND_HALF_LONG_M
        across = abs(-dx * math.sin(axis) + dy * math.cos(axis)) - HAND_HALF_WIDE_M
        if along > 0 and across > 0:
            gap = math.hypot(along, across)
        else:
            gap = max(along, across)
        nearest = min(nearest, gap - half)
    return nearest


def finger_clear(block, yaw, others):
    # Open, the pads land FINGER_HALF_OPEN_M either side of the block along
    # the finger axis. A pad landing inside a neighbour's oriented footprint,
    # grown by the pad and a clearance, is a collision (run 0010: the descent
    # to grasp fired the reflex). A circle of the longest extent was too
    # cautious (run 0013).
    margin = FINGER_PAD_HALF_M + NEIGHBOUR_CLEAR_M
    axis = finger_axis(yaw)
    for sign in (1.0, -1.0):
        fx = block["x"] + sign * FINGER_HALF_OPEN_M * math.cos(axis)
        fy = block["y"] + sign * FINGER_HALF_OPEN_M * math.sin(axis)
        for ox, oy, oyaw, long_half, short_half, tall in others:
            dx, dy = fx - ox, fy - oy
            along = dx * math.cos(oyaw) + dy * math.sin(oyaw)
            across = -dx * math.sin(oyaw) + dy * math.cos(oyaw)
            if abs(along) < long_half + margin and abs(across) < short_half + margin:
                return [round(ox, 3), round(oy, 3)]
    return None


TURNED_FOR = [None]  # why choose_yaw turned the grasp 90 degrees, for the leg record


def choose_yaw(block, others):
    """The grasp across the short axis, or the neighbour that blocks it.

    Closing across the length is not a fallback: with 80 mm between the pads
    and a 55 mm block the margin is 12 mm a side, inside the localization
    error -- which, it turned out, is the grasp every run before 0106 made.
    """
    TURNED_FOR[0] = None
    yaw, camera_room, margin = grasp_yaw(block, others)
    blocked_by = finger_clear(block, yaw, others)
    if blocked_by is None and margin < LIMIT_MARGIN_RAD:
        blocked_by = ["joints", margin]
    if blocked_by is None and camera_room < CAMERA_CLEAR_M:
        blocked_by = ["camera", round(camera_room, 3)]
    if blocked_by is None and hand_clearance(block, yaw) < HAND_CLEAR_M:
        blocked_by = ["hand", round(hand_clearance(block, yaw), 3)]
    if blocked_by is not None:
        # The fingers' line is blocked across the width; a bleed-inflated
        # footprint can also have the axes the wrong way round (run 0145:
        # "blocked" by green 6 cm off along what was really the width). Try
        # the fingers turned 90 degrees: across the length, 12 mm of margin
        # a side, with the shifted retries to cover it.
        for candidate in (fold(yaw + math.pi / 2.0), fold(yaw - math.pi / 2.0)):
            alt_margin = yaw_margin(block, candidate)
            if alt_margin < LIMIT_MARGIN_RAD:
                continue
            if finger_clear(block, candidate, others) is not None:
                continue
            if camera_clearance(block, candidate, others) < CAMERA_CLEAR_M:
                continue
            if hand_clearance(block, candidate) < HAND_CLEAR_M:
                continue
            TURNED_FOR[0] = blocked_by
            return candidate, None
    return yaw, blocked_by


def contact_ee_z(block):
    vertical = BLOCK_LONG_M if block.get("standing") or block["footprint"] < 0.045 else BLOCK_FLAT_M
    return TABLE_Z + (vertical - GRASP_OFFSET)


SWING_RAD = 2.0  # a move needing more joint travel than this tries the hand turned 180 degrees


def swing(x, y, z, quat):
    """Joint travel from here to the IK solution for this pose; None if none."""
    ik = solve_ik(Pose(position=[x, y, z], quaternion_wxyz=quat, frame="base"))
    if not ik.ok:
        return None
    here = get_robot_state().joint_positions["primary"]
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(ik.joint_positions, here)))


def pose(x, y, z, quat):
    """A down-pointing pose to move to, with the hand turned 180 degrees about
    its axis when that is a much shorter way there.

    The planner interpolates in joint space to the IK solution nearest the
    arm; when the wrist cannot turn as far as asked, that solution is the
    arm's other configuration, 4-6.5 rad away, and the straight joint path
    between them swings the hand up to z 0.7-0.8: the workspace guard refused
    it three times in 28 runs (1060 retreat, 1077 carry, 1078 approach,
    2026-11-25; 1078 offline: 6.37 rad as asked, 1.52 turned, never above
    6 cm). The jaws and the blocks are symmetric under the half turn, so it
    grasps, carries and places the same. Asked-for unless it needs a swing."""
    asked = swing(x, y, z, quat)
    if asked is None or asked > SWING_RAD:
        turned = [-quat[3], quat[2], -quat[1], quat[0]]
        other = swing(x, y, z, turned)
        if other is not None and (asked is None or other < asked):
            quat = turned
    return {"position": [x, y, z], "frame": "base", "quaternion_wxyz": quat}


def pick(block, yaw):
    quat = down_quat(yaw)
    top = block["top"]
    if not block.get("standing"):
        # A lying block's top is where its 28 mm puts it; a mask's bleed can
        # read it a centimetre high (0.0545, run 0339), and a grasp floor set
        # from that put a pad standing on the block within the near-floor
        # band, so the "floor" close met air, eleven times.
        top = min(top, LYING_TOP_MAX)
    grasp_z = max(top - GRASP_OFFSET, TABLE_Z + 0.008)
    turned = False
    recentred = False
    relooked = False
    trust_relook = True
    open_gripper()
    if not must(move_to_pose(pose(block["x"], block["y"], SAFE_Z, quat),
                             max_steps=LONG_MOVE_STEPS), "hover"):
        return None
    # The last centimetres by contact descent with the floor at the grasp
    # height: the open-loop generator once stopped 8 mm high inside its joint
    # tolerance and still reported converged, and the pads then closed above
    # the block (run 0015). The hand reaches a floor to a millimetre; a
    # contact stop above it means a pad is standing on the block, i.e. the
    # block lies off along the finger axis by more than the open fingers
    # forgive -- so the approach is retried shifted along that axis (runs
    # 0033, 0049: the eye's look-to-look wobble on a loose mount is ~2 cm).
    # Shifts along the finger axis (a pad on the block, or air: the block is
    # off along the fingers) and across it (air with the block off the
    # pads' line). The eye after a camera change can be 4 cm out; across the
    # width the straddle forgives 2.6 cm along the fingers and ~2 across.
    shifts = [(0.0, 0.0), (0.025, 0.0), (-0.025, 0.0), (0.05, 0.0), (-0.05, 0.0),
              (0.0, 0.025), (0.0, -0.025), (0.025, 0.025), (-0.025, -0.025),
              (0.025, -0.025), (-0.025, 0.025)]
    axis = finger_axis(yaw)
    x0, y0 = block["x"], block["y"]
    attempts = []
    held = 0.0
    queue = list(shifts)
    while queue and len(attempts) < MAX_APPROACHES:
        along, across = queue.pop(0)
        x = x0 + along * math.cos(axis) - across * math.sin(axis)
        if x > PICK_X_MAX:
            continue  # an attempt that far forward would sweep the block off the table
        y = y0 + along * math.sin(axis) + across * math.cos(axis)
        if not must(move_to_pose(pose(x, y, grasp_z + PRE_PLACE_ABOVE_M, quat),
                                 max_steps=LONG_MOVE_STEPS), "approach"):
            return None
        reach = franka_real.descend_to_contact(floor_z=grasp_z)
        if not must(reach, "descend"):
            return None
        stop = reach.diagnostics["stop"]
        contact_z = reach.diagnostics["contact_z"]
        if stop == "contact" and contact_z is not None and contact_z - grasp_z < NEAR_FLOOR_M:
            # The pads met the table a few millimetres above the floor: the
            # front of the table stands ~5 mm higher than the row (measured
            # 2026-11-17), and at the spare spot D the lying-block floor sat
            # 2 mm below where the pads touch, so every descent stopped on
            # "contact" and each retry shoved the block (run 0300). The pads
            # straddle the block at this height all the same: close.
            stop = "floor"
            attempt_stop = "floor_by_contact"
        else:
            attempt_stop = stop
        attempt = {"along": along, "across": across, "stop": attempt_stop, "z": contact_z}
        attempts.append(attempt)
        if stop == "contact":
            # A pad on the block pushes it (Doug watched it, run 0125: the
            # block moved and the shifted retries closed on empty air). Look
            # again from the hover height before searching any further, and
            # search around where the block is now.
            if not must(move_to_pose(pose(x, y, SAFE_Z, quat), max_steps=LONG_MOVE_STEPS),
                        "re_look"):
                return None
            seen = see_lying([x0, y0], 0.08) if trust_relook else None
            if seen is not None:
                sx, sy = float(seen.pose.position[0]), float(seen.pose.position[1])
                attempt["moved_to"] = [round(sx, 4), round(sy, 4)]
                x0, y0 = sx, sy
            if along == 0.0 and across == 0.0 and not turned:
                # A pad on the block with the hand centred over it means the
                # fingers travel along its length and a pad meets its end
                # (run 0209: the same contact at zero shift through five
                # re-looks). Turn the fingers 90 degrees before shifting.
                yaw = fold(yaw + math.pi / 2.0)
                quat = down_quat(yaw)
                axis = finger_axis(yaw)
                turned = True
                attempt["turned"] = True
                queue = list(shifts)
            elif (along == 0.0 and across == 0.0 and trust_relook
                  and math.hypot(x0 - block["x"], y0 - block["y"]) > RELOOK_TRUST_M):
                # The fingers are turned, the hand is centred where the
                # re-look from the hover put the block, and a pad is on it
                # again: that look is not telling the truth (run 0315: the
                # hover read the blue 3 cm from the survey's reading, and
                # twelve descents on its spot all met a block). The survey
                # saw it well enough for a pad to find it; search from there.
                trust_relook = False
                x0, y0 = block["x"], block["y"]
                attempt["reverted_to_survey"] = True
                queue = list(shifts)
            else:
                # The search starts over around where the block is now (run
                # 0206: after a re-look only one shift remained, and it missed).
                queue = [shift for shift in shifts if shift != (along, across)]
            continue
        if stop == "floor":
            set_gripper(0.25)
            held = float(get_robot_state().gripper_positions["primary"])
            attempt["held"] = round(held, 3)
            if held >= LENGTHWISE_HELD and not turned and not block.get("standing"):
                # The pads closed on the block's 56 mm length, not its 28 mm
                # width: a bleed-inflated mask had the axes the wrong way
                # round. That grip has 12 mm of margin and let go on the
                # carry (run 0286). The gripper reading is the tell: open,
                # turn the fingers 90 degrees, and grasp again.
                attempt["lengthwise"] = True
                open_gripper()
                if not must(move_to_pose(pose(x, y, grasp_z + PRE_PLACE_ABOVE_M, quat),
                                         max_steps=LONG_MOVE_STEPS), "re_approach"):
                    return None
                yaw = fold(yaw + math.pi / 2.0)
                quat = down_quat(yaw)
                axis = finger_axis(yaw)
                turned = True
                x0, y0 = x, y
                queue = list(shifts)
                continue
            if HELD_MIN <= held < HELD_SQUARE and not recentred:
                # The pads closed on a corner or an edge, not across the
                # block (run 0297: a 17 mm hold on a 28 mm block slipped out
                # before the carry). Open, look again from above to recentre,
                # and search again from there, once.
                attempt["corner"] = True
                recentred = True
                open_gripper()
                if not must(move_to_pose(pose(x, y, SAFE_Z, quat), max_steps=LONG_MOVE_STEPS),
                            "re_look"):
                    return None
                seen = see_lying([x0, y0], 0.08)
                if seen is not None:
                    x0, y0 = float(seen.pose.position[0]), float(seen.pose.position[1])
                    attempt["moved_to"] = [round(x0, 4), round(y0, 4)]
                queue = list(shifts)
                continue
            if held >= HELD_MIN:
                block["x"], block["y"] = x, y  # where the fingers actually hold it
                break
            open_gripper()
            if along == 0.0 and across == 0.0 and not relooked:
                # Air at the hand's first, centred close: the survey from
                # 33 cm up had the block somewhere else (run 0303: a block
                # on end read as lying, the fingers closing 3 cm beside it,
                # eleven times). Look again from the hover, straight above,
                # where the top face is unmistakable, and search from there.
                relooked = True
                attempt["relooked"] = True
                if not must(move_to_pose(pose(x, y, SAFE_Z, quat), max_steps=LONG_MOVE_STEPS),
                            "re_look"):
                    return None
                seen = see_lying([x0, y0], 0.10)
                if seen is not None:
                    x0, y0 = float(seen.pose.position[0]), float(seen.pose.position[1])
                    ext = [float(v) for v in seen.extents]
                    top = float(seen.pose.position[2]) + ext[2] / 2.0
                    attempt["moved_to"] = [round(x0, 4), round(y0, 4), round(top, 4)]
                    if is_standing(top, max(ext[0], ext[1])) and not block.get("standing"):
                        block["standing"] = True
                        block["top"] = top
                        grasp_z = max(top - GRASP_OFFSET, TABLE_Z + 0.008)
                queue = list(shifts)
                continue
        if not must(move_to_pose(pose(x, y, grasp_z + PRE_PLACE_ABOVE_M, quat),
                                 max_steps=LONG_MOVE_STEPS), "re_approach"):
            return None
    else:
        open_gripper()
        must(move_to_pose(pose(x0, y0, SAFE_Z, quat), max_steps=LONG_MOVE_STEPS), "lift")
        last = attempts[-1]
        return {"held": held, "quat": quat, "ok": False,
                "approach": "air" if last["stop"] == "floor" else last["stop"],
                "approach_z": last["z"], "attempts": attempts}
    if not must(move_to_pose(pose(block["x"], block["y"], CARRY_Z, quat),
                             max_steps=LONG_MOVE_STEPS), "lift"):
        return None
    return {"held": held, "quat": quat, "ok": True, "attempts": attempts}


def blocks_in_view():
    """Every block in one look from above the row's centre: (x, y) pairs.

    One look serves every spot: a survey straight above a far spot (D at
    x 0.60) left the motion generator unconverged at the edge of reach
    (run 0178), and the row-centre look sees all the spots anyway.
    """
    if not must(survey(0.50, -0.05), "survey"):
        return None
    found = segment_text("wrist", "block")
    if not found.ok:
        return []
    depth = get_observation().cameras["wrist"].depth_m
    seen = []
    for seg in found.segmentations[:12]:
        if float(seg.score) < 0.3 or not has_depth(seg, depth):
            continue
        geometry = estimate_geometry(mask_to_point_cloud(seg, "wrist", "base"))
        if max(float(v) for v in geometry.extents) > 0.12:
            continue
        seen.append((float(geometry.pose.position[0]), float(geometry.pose.position[1]), 0.0))
    if CLUTTERED:
        # Things that are not blocks are kept clear of by their own size: a
        # plush toy reads 10-12 cm across (run 9701), and a spot beside it
        # would put the fingers or the camera into it.
        for prompt in OBSTACLE_PROMPTS:
            other = segment_text("wrist", prompt)
            if not other.ok:
                continue
            for seg in other.segmentations[:8]:
                if float(seg.score) < OBSTACLE_SCORE or not has_depth(seg, depth):
                    continue
                geometry = estimate_geometry(mask_to_point_cloud(seg, "wrist", "base"))
                extents = [float(v) for v in geometry.extents]
                if max(extents) > OBSTACLE_MAX_M:
                    continue
                seen.append((float(geometry.pose.position[0]), float(geometry.pose.position[1]),
                             max(extents[0], extents[1]) / 2.0))
    return seen


def spot_clear(spot, seen, clear=TARGET_CLEAR_M):
    """Whether nothing in `seen` sits within `clear` of a place spot,
    counted from an obstacle's edge (its half-size) rather than its centre."""
    for px, py, half in seen:
        if math.hypot(px - spot[0], py - spot[1]) < clear + half:
            return False
    return True


def clearance(spot, seen):
    """Distance from a spot to the nearest thing in `seen`, from its edge."""
    nearest = 1.0
    for px, py, half in seen:
        nearest = min(nearest, math.hypot(px - spot[0], py - spot[1]) - half)
    return nearest


def random_goal(block, seen):
    """A spot drawn across the band, at least GOAL_FROM_BLOCK_M from the block:
    the first with GOAL_CLEAR_M around it, else the roomiest drawn that still
    has TARGET_CLEAR_M (a crowded band: 12 of 52 tables in runs 1073-1084)."""
    roomiest = None
    for attempt in range(GOAL_TRIES):
        spot = [round(uniform(BAND_X[0], BAND_X[1]), 3), round(uniform(BAND_Y[0], BAND_Y[1]), 3)]
        if math.hypot(spot[0] - block["x"], spot[1] - block["y"]) < GOAL_FROM_BLOCK_M:
            continue
        room = clearance(spot, seen)
        if room >= GOAL_CLEAR_M:
            return spot
        if room >= TARGET_CLEAR_M and (roomiest is None or room > roomiest[0]):
            roomiest = [room, spot]
    return None if roomiest is None else roomiest[1]


def set_down(expect_z):
    """Put a held block down where the hand is, then open.

    For a carry the guard refused or a move that failed with the block in the
    jaws: go_home opens them before it moves, and run 1077 (2026-11-25)
    dropped blue from lift height onto the floor that way. Where the hand
    stops is over the spot the block was just picked from (a refused carry
    never moves) or over the clear goal (a failed pre-place), so the way down
    is clear."""
    FAILED_MOVE["set_down"] = True
    franka_real.announce("a move failed while holding the block: setting it down here")
    franka_real.descend_to_contact(floor_z=max(expect_z - FLOOR_BELOW_M, 0.004))
    open_gripper()


def place(block, grasp, slot):
    # No "unwinding" here. A base joint past 90 degrees is the arm's normal
    # reach for a block lying across the table (yaw ~80: the solver has no
    # solution near the home branch at all, checked offline after run 0357),
    # and go_home opens the jaws before it moves: the one attempt dropped
    # blue at the front edge (run 0357). What failed in run 0355 was a carry
    # yaw with the wrist at its stop, and that is yaw_margin's job now.
    expect_z = contact_ee_z(block)
    quat = grasp["quat"]
    if not must(move_to_pose(pose(slot[0], slot[1], CARRY_Z, quat),
                             max_steps=LONG_MOVE_STEPS), "carry"):
        set_down(expect_z)
        return None
    if not must(move_to_pose(pose(slot[0], slot[1], expect_z + PRE_PLACE_ABOVE_M, quat),
                             max_steps=LONG_MOVE_STEPS), "pre_place"):
        set_down(expect_z)
        return None
    touch = franka_real.descend_to_contact(floor_z=max(expect_z - FLOOR_BELOW_M, 0.004))
    must(touch, "lower")
    report = touch.diagnostics if touch.ok else {}
    # Where the hand is at release is where the block is, to a few mm: the
    # truth the eye is checked against after the re-localize.
    hand = get_robot_state().end_effector_poses["primary"].position
    truth = [float(hand[0]), float(hand[1])]
    set_gripper(min(1.0, grasp["held"] + 0.2))
    must(move_to_pose(pose(slot[0], slot[1], SAFE_Z, quat), max_steps=LONG_MOVE_STEPS),
         "retreat")
    open_gripper()
    return {"expected_z": round(expect_z, 4),
            "contact": bool(touch.ok and report.get("contact")),
            "contact_z": report.get("contact_z"),
            "stop": report.get("stop"),
            "force_rise_n": report.get("force_rise_n"),
            "lag_m": report.get("lag_m"),
            "drift_xy_m": report.get("drift_xy_m"),
            "released_at": [round(truth[0], 4), round(truth[1], 4)]}


def cm(p):
    return "(" + str(int(round(p[0] * 100))) + ", " + str(int(round(p[1] * 100))) + ")"


def policy_instruction(block, target):
    # The words the per-leg training episodes carry (franka_raw_to_lerobot.py
    # --per-leg names the block by the program's own noun): since the random-
    # goal campaigns that is "carry the blue rectangular block from (52, -15)
    # to (53, 0)", about 2,100 of v4's 2,700 instructions. The bare "blue block"
    # is the old fixed-spot wording; offline on the bench's own first
    # observations it sent 11 of 30 first chunks up to survey height, against 1
    # of 30 with the trained words (2026-11-28).
    return "carry the " + COLOUR + " rectangular block from " + cm([block["x"], block["y"]]) + " to " + cm(target)


def hand_now():
    state = get_robot_state()
    p = state.end_effector_poses["primary"].position
    return [float(p[0]), float(p[1]), float(p[2])], float(state.gripper_positions["primary"])


def policy_reach(block, target):
    """The policy drives from the open hover over the block until it first
    closes or gets down to grasp height; then the jaws open and the hand
    lifts straight up. Returns what the policy did, for the leg record."""
    record = {"steps": HYBRID_STEPS, "chunks": 0, "handoff": None}
    open_gripper()
    if not must(move_to_pose({"position": [block["x"], block["y"], SAFE_Z], "frame": "base",
                              "rpy_deg": [180.0, 0.0, 0.0]}, max_steps=LONG_MOVE_STEPS),
                "policy_start"):
        record["handoff"] = "start_failed"
        return record
    instruction = policy_instruction(block, target)
    record["instruction"] = instruction
    budget = int(HYBRID_REACH_S * 20 / HYBRID_STEPS)
    while record["chunks"] < budget:
        chunk = franka_real.policy_chunk(policy="current", steps=HYBRID_STEPS, instruction=instruction)
        record["chunks"] += 1
        xyz, width = hand_now()
        if not chunk.ok:
            record["handoff"] = "chunk_stopped"
            record["chunk_error"] = str(chunk.error.code) + ": " + str(chunk.error.message)[:160]
            break
        if width < HYBRID_CLOSING:
            record["handoff"] = "closing"
            break
        if xyz[2] < HYBRID_DOWN_Z:
            record["handoff"] = "down"
            break
    if record["handoff"] is None:
        record["handoff"] = "budget"
    xyz, width = hand_now()
    record["hand"] = [round(xyz[0], 4), round(xyz[1], 4), round(xyz[2], 4)]
    record["width"] = round(width, 3)
    record["offset_xy"] = [round(xyz[0] - block["x"], 4), round(xyz[1] - block["y"], 4)]
    record["offset_m"] = round(math.hypot(xyz[0] - block["x"], xyz[1] - block["y"]), 4)
    open_gripper()
    if not must(move_to_pose({"position": [xyz[0], xyz[1], SAFE_Z], "frame": "base",
                              "rpy_deg": [180.0, 0.0, 0.0]}, max_steps=LONG_MOVE_STEPS),
                "policy_lift"):
        record["lift_failed"] = True
    return record


def policy_place(block, grasp, target):
    """With the block held at carry height after this program's grasp, the
    policy carries and places until it lets go; then the hand opens and lifts.
    Returns place()'s kind of record, or None when the policy did not let go
    (the caller sets the block down by program)."""
    instruction = policy_instruction(block, target)
    record = {"steps": HYBRID_STEPS, "chunks": 0, "instruction": instruction, "released": False,
              "release_max_z": HYBRID_RELEASE_MAX_Z, "release_held": 0, "release_held_chunks": 0}
    budget = int(HYBRID_PLACE_S * 20 / HYBRID_STEPS)
    while record["chunks"] < budget:
        chunk = franka_real.policy_chunk(policy="current", steps=HYBRID_STEPS, instruction=instruction,
                                         release_max_z=HYBRID_RELEASE_MAX_Z)
        record["chunks"] += 1
        xyz, width = hand_now()
        if not chunk.ok:
            record["chunk_error"] = str(chunk.error.code) + ": " + str(chunk.error.message)[:160]
            break
        held = int((chunk.diagnostics or {}).get("release_held") or 0)
        if held:
            # the policy tried to let go with the hand high: count it
            record["release_held"] += held
            record["release_held_chunks"] += 1
        if width > HYBRID_HELD_MAX:
            record["released"] = True
            break
    xyz, width = hand_now()
    record["hand"] = [round(xyz[0], 4), round(xyz[1], 4), round(xyz[2], 4)]
    record["to_goal_m"] = round(math.hypot(xyz[0] - target[0], xyz[1] - target[1]), 4)
    if not record["released"]:
        return None, record
    open_gripper()
    must(move_to_pose({"position": [xyz[0], xyz[1], SAFE_Z], "frame": "base",
                       "rpy_deg": [180.0, 0.0, 0.0]}, max_steps=LONG_MOVE_STEPS), "policy_retreat")
    return {"placed_by": "policy", "released_at": [round(xyz[0], 4), round(xyz[1], 4)]}, record


def say(text):
    # For the bench's status page (franka_real.announce, 2026-11-25); a no-op without one.
    franka_real.announce("leg " + str(len(legs)) + "/" + str(2 * ROUND_TRIPS) + ": " + text)


legs = []
franka_real.announce("round trip, " + ("random goals" if VARIED else "fixed spots") + ": going home")
go_home()  # start from home: a run can begin wherever the last one left the arm (run 0121)
origin = FIRST_LOOKS[0]
rehome = False
# Varied mode: each leg after the first carries a colour drawn at random, so
# the block named is often not the one under the hand (Doug, 2026-11-25). In
# the fixed round trips every leg began open over the block it was about to
# carry -- the one the last leg put down -- so a policy never needed the words
# or the image to know what to grasp, and SmolVLA went to remembered spots.
# Where each colour was last seen; a colour not seen yet is searched for.
known = {}
# A colour the hand cannot get (not found in the band, or the move to pick it
# refused) is skipped and the run goes on with the others (Doug, 2026-11-28:
# run 2111 stopped the gate over a green block just outside the old x limit).
# A skipped leg is not counted; the run is ok when every carry it made verified.
unreachable = set()
skipped = []


def skip(leg, why):
    unreachable.add(COLOUR)
    known.pop(COLOUR, None)
    skipped.append({"trip": leg["trip"], "colour": COLOUR, "why": why, "from": leg.get("from"),
                    "stage": FAILED_MOVE["stage"], "error": FAILED_MOVE["error"]})
    legs.pop()
    say("skipping the " + COLOUR + " " + NOUN + " (" + why.replace("_", " ") + "); going on with the others")


def can_skip():
    return VARIED and len(legs) > 1 and len(unreachable | {COLOUR}) < len(COLOURS)


for trip in range(ROUND_TRIPS):
    for outbound in (True, False):
        leg = {"trip": trip, "from": origin, "status": "started"}
        legs.append(leg)
        if VARIED and len(legs) > 1:
            last = COLOUR
            choices = [c for c in COLOURS if c not in unreachable] or COLOURS
            COLOUR = choices[min(int(uniform(0, len(choices))), len(choices) - 1)]
            if COLOUR != last:
                origin = known.get(COLOUR)
                leg["from"] = origin
        say("looking for the " + COLOUR + " " + NOUN)
        if len(legs) > 1 and origin is None:
            block = None
            for look in FIRST_LOOKS:
                block = find(look, FIRST_NEAR_M)
                if block is not None:
                    break
        elif len(legs) == 1:
            block = None
            # The seed's colour first; if no lying block of it is within the
            # hand's working area (red at the table's edge, runs 0173, 0182),
            # the next colour, so the arm keeps practising.
            for colour in [COLOUR] + [c for c in COLOURS if c != COLOUR]:
                COLOUR = colour
                for look in FIRST_LOOKS:
                    block = find(look, FIRST_NEAR_M)
                    if block is not None:
                        break
                if block is not None:
                    break
        else:
            block = find(origin, NEAR_M)
            if block is None and VARIED:
                # Knocked or misread since it was last seen: search the band.
                for look in FIRST_LOOKS:
                    block = find(look, FIRST_NEAR_M)
                    if block is not None:
                        break
        leg["colour"] = COLOUR
        leg["object"] = COLOUR + " " + NOUN
        if block is None and can_skip():
            skip(leg, "not_found")
            continue
        if block is None:
            leg["status"] = "not_found"
            say("could not find the " + COLOUR + " " + NOUN)
            break
        if len(legs) == 1:
            # A block found far from A (probing shoves it) goes home first;
            # the legs then alternate from there.
            rehome = math.hypot(block["x"] - A[0], block["y"] - A[1]) > REHOME_M
            leg["rehome"] = rehome
        target = (A if rehome else B) if outbound else (B if rehome else A)
        # A spot with another block in it (run 0085 left the lime standing at
        # A) is not a place; take the first clear spot that is not where the
        # block already is, or stop.
        chosen = None
        seen = blocks_in_view()
        if seen is None:
            leg["status"] = "move_failed"
            break
        if VARIED:
            # A goal drawn across the band; the fixed spots stay as the fallback.
            leg["seen"] = [[round(s[0], 3), round(s[1], 3), round(s[2], 3)] for s in seen]
            drawn = random_goal(block, seen)
            if drawn is not None:
                target = drawn
        for spot in (target, B if target == A else A, C, D, E, F, G):
            if math.hypot(spot[0] - block["x"], spot[1] - block["y"]) < TARGET_CLEAR_M:
                continue
            if spot_clear(spot, seen):
                chosen = spot
                break
        if chosen is None:
            leg["status"] = "target_blocked"
            break
        leg["target_moved"] = chosen != target
        target = chosen
        leg["to"] = target
        leg["picked_from"] = [round(block["x"], 4), round(block["y"], 4)]
        leg["footprint"] = round(block["footprint"], 4)
        leg["standing"] = bool(block["standing"])
        if HYBRID:
            say("the policy reaches for the " + COLOUR + " " + NOUN)
            reach = policy_reach(block, target)
            leg["policy_reach"] = reach
            if reach.get("handoff") == "start_failed" or reach.get("lift_failed"):
                leg["status"] = "move_failed"
                break
            # The policy may have nudged it: look again before the grasp.
            again = find([block["x"], block["y"]])
            if again is None:
                leg["status"] = "lost_after_policy"
                break
            reach["block_moved_m"] = round(math.hypot(again["x"] - block["x"], again["y"] - block["y"]), 4)
            block = again
            leg["picked_from"] = [round(block["x"], 4), round(block["y"], 4)]
            leg["footprint"] = round(block["footprint"], 4)
            leg["standing"] = bool(block["standing"])
            if math.hypot(target[0] - block["x"], target[1] - block["y"]) < TARGET_CLEAR_M:
                leg["status"] = "target_blocked"
                break
        others = neighbours(block)
        NEXT_SLOT[0] = target
        TALL[0] = [s for s in seen if s[2] > 0]  # blocks_in_view gives blocks a half size of 0
        yaw, blocked_by = choose_yaw(block, others)
        leg["neighbours"] = [[round(o[0], 3), round(o[1], 3)] for o in others]
        leg["grasp_yaw_deg"] = round(math.degrees(yaw), 1)
        leg["hand_clearance_m"] = round(hand_clearance(block, yaw), 3)
        if TURNED_FOR[0] is not None:
            leg["turned_for"] = TURNED_FOR[0]
        if blocked_by is not None:
            leg["status"] = "blocked"
            leg["blocked_by"] = blocked_by
            break
        say("picking up the " + COLOUR + " " + NOUN + " at " + cm([block["x"], block["y"]]))
        grasp = pick(block, yaw)
        if grasp is None and can_skip():
            # Nothing is held: back up to the safe height above the block and
            # go on with another colour, if the arm will go there.
            open_gripper()
            if must(move_to_pose(pose(block["x"], block["y"], SAFE_Z, down_quat(yaw)),
                                 max_steps=LONG_MOVE_STEPS), "skip_retreat"):
                skip(leg, "pick_refused")
                continue
        if grasp is None:
            leg["status"] = "move_failed"
            break
        leg["held"] = round(grasp["held"], 3)
        leg["approach_attempts"] = grasp.get("attempts")
        if not grasp["ok"]:
            leg["status"] = "air_close" if grasp.get("approach") == "air" else "approach_blocked"
            leg["approach"] = grasp.get("approach")
            leg["approach_z"] = grasp.get("approach_z")
            break
        say("carrying the " + COLOUR + " " + NOUN + " to " + cm(target))
        if HYBRID == "reach_place":
            placed, place_record = policy_place(block, grasp, target)
            leg["policy_place"] = place_record
            if placed is None:
                # The policy kept hold (or stopped): the program puts it down
                # where the hand is, as after any failed carry.
                set_down(contact_ee_z(block))
                must(move_to_pose(pose(place_record["hand"][0], place_record["hand"][1], SAFE_Z,
                                       grasp["quat"]), max_steps=LONG_MOVE_STEPS), "retreat")
                leg["status"] = "policy_kept_hold"
                break
        else:
            placed = place(block, grasp, target)
        if placed is None:
            leg["status"] = "move_failed"
            break
        leg.update(placed)
        # The verify looks wide: the hand just put the block
        # here, and an untaught eye (new bracket, run 0085) can read it 10 cm
        # off -- which is exactly the residual the verify exists to report.
        say("checking where it landed")
        after = find(target, VERIFY_LOOK_M)
        if after is None:
            # One wild look (run 0185: the block read 24 cm from where the
            # hand had just released it) is not a lost block: look once more.
            after = find(target, VERIFY_LOOK_M)
        leg["eye_level"] = franka_real.get_controller_metadata().get("wrist_level")
        if after is None:
            leg["status"] = "lost"
            break
        error = math.hypot(after["x"] - target[0], after["y"] - target[1])
        leg["found_at"] = [round(after["x"], 4), round(after["y"], 4)]
        leg["error_m"] = round(error, 4)
        slipped = math.hypot(after["x"] - placed["released_at"][0],
                             after["y"] - placed["released_at"][1])
        if slipped > DROPPED_M:
            # The block is nowhere near where the hand released it: it left
            # the jaws on the carry (runs 0189, 0202), and that is not an eye
            # error to learn from (a 16 cm "residual" once went in at half
            # weight and bent the correction by 8 cm).
            leg["status"] = "dropped"
            leg["slipped_m"] = round(slipped, 4)
            break
        # Report the placement residual: seen against released-at. Recorded,
        # not taught (weight 0): the lessons walked the correction 3 cm in
        # one run (0351, every residual +2-3 cm in base y, none shrinking)
        # and at 6 cm the survey and the hover disagreed by 6 cm and the pads
        # closed on air (0353). Touch, first in every batch, is the authority
        # until the controlled test says what a placement residual measures.
        lesson = franka_real.report_hand_eye_residual(
            [after["x"], after["y"]], placed["released_at"], weight=0.0)
        leg["eye_residual_xy"] = lesson["residual_xy"]
        leg["eye_drift"] = bool(lesson["drift"])
        leg["eye_offset_xyz"] = lesson["offset_xyz"]
        looks = 1
        while lesson["drift"] and looks < 3:
            # A large residual: look again before calling the placement
            # off-target (run 0065: a 29 mm jump on one look).
            again = find(target)
            if again is None:
                break
            looks += 1
            after = again
            error = math.hypot(after["x"] - target[0], after["y"] - target[1])
            lesson = franka_real.report_hand_eye_residual(
                [after["x"], after["y"]], placed["released_at"], weight=0.0)
            leg["found_at"] = [round(after["x"], 4), round(after["y"], 4)]
            leg["error_m"] = round(error, 4)
            leg["eye_residual_xy"] = lesson["residual_xy"]
            leg["eye_offset_xyz"] = lesson["offset_xyz"]
        leg["looks"] = looks
        leg["status"] = "verified" if error < VERIFY_M else "off_target"
        say(leg["status"] + ", " + str(int(round(error * 1000))) + " mm from the goal")
        origin = [after["x"], after["y"]]
        known[COLOUR] = origin
        if leg["status"] != "verified":
            # An off-target block may be against a neighbour; the next pick
            # would be a gamble (run 0010: a 33 mm miss, then the descent to
            # grasp fired the reflex). Stop and say so.
            break
    if legs[-1]["status"] != "verified":
        if legs[-1]["status"] not in ("not_found", "off_target"):
            say("stopped: " + legs[-1]["status"].replace("_", " "))
        break
verified = sum(1 for leg in legs if leg["status"] == "verified")
franka_real.announce(str(verified) + " of " + str(2 * ROUND_TRIPS) + " legs verified; going home")
go_home()

result = {
    # Every leg verified is the task done. A move that failed and was got
    # past (run 1901: one survey stopped by a reflex in clear air, the next
    # look found the block, six legs verified) is kept in stage and error,
    # but it is not a table that needs a hand, and it stopped the gate.
    # Skipped colours (out of reach) are not legs: every carry made verified.
    "ok": verified > 0 and verified == len(legs) and verified + len(skipped) >= 2 * ROUND_TRIPS,
    "skipped": skipped,
    "colour": COLOUR,
    "object": COLOUR + " " + NOUN,
    "spot_mode": "random" if VARIED else "fixed",
    "hybrid": HYBRID,
    "spots": {"A": A, "B": B, "C": C, "D": D, "E": E, "F": F, "G": G},
    "verified": verified,
    "of": 2 * ROUND_TRIPS,
    "legs": legs,
    "stage": FAILED_MOVE["stage"],
    "error": FAILED_MOVE["error"],
    "set_down": FAILED_MOVE["set_down"],
}
