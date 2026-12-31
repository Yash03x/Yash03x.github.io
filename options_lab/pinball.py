"""Deterministic Pinball dynamics. Coordinates increase rightward and downward."""

from math import hypot, sqrt

State = tuple[float, float, float, float]
START = (0.10, 0.10, 0.0, 0.0)
GOAL = (0.89, 0.88)
GOAL_RADIUS = 0.068
RADIUS = 0.015
DT = 0.035
DRAG = 0.995
IMPULSE = 0.2
ACTIONS = ("right", "down", "left", "up", "coast")
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1), (0, 0))
TIMEOUT = 10_000
# Convex polygons, clockwise on screen. Narrow tips leave room to bank a shot.
OBSTACLES = (
    ((0.32, 0.085), (0.41, 0.085), (0.48, 0.37), (0.39, 0.45)),
    ((0.075, 0.53), (0.29, 0.49), (0.22, 0.62), (0.075, 0.62)),
    ((0.63, 0.51), (0.74, 0.56), (0.47, 0.84), (0.39, 0.75)),
    ((0.80, 0.20), (0.92, 0.32), (0.80, 0.40), (0.71, 0.30)),
)
_EPS = 1e-12


def _prepare(vertices):
    xs, ys = zip(*vertices)
    bounds = (min(xs) - RADIUS, max(xs) + RADIUS, min(ys) - RADIUS, max(ys) + RADIUS)
    edges = []
    for (x, y), (xx, yy) in zip(vertices, vertices[1:] + vertices[:1]):
        dx, dy = xx - x, yy - y
        length = hypot(dx, dy)
        # The outward normal points away from the solid side of this edge.
        edges.append((x, y, dy / length, -dx / length, length))
    return bounds, edges


_SOLIDS = tuple(_prepare(poly) for poly in OBSTACLES)


def _entry(dx, dy, vx, vy, speed2, radius):
    """First contact with a disk, measured in time from outside the disk."""
    approach = -(dx * vx + dy * vy)
    if approach <= 0:
        return float("inf")
    discriminant = speed2 * radius**2 - (dx * vy - dy * vx) ** 2
    if discriminant <= 0:
        return float("inf")
    return (approach - sqrt(discriminant)) / speed2


def _advance(x, y, vx, vy):
    """Trace a disk by sweeping its center against offset faces and round corners."""
    remaining = DT
    speed2 = vx * vx + vy * vy
    if speed2 == 0:
        return (x, y, vx, vy), False

    # This layout's gaps exceed one step, except for adjoining arena walls.
    for _ in range(8):
        t = remaining
        normal = None
        if vx and (tx := ((1 - RADIUS if vx > 0 else RADIUS) - x) / vx) <= t:
            t, normal = max(0.0, tx), (1.0, 0.0)
        if vy and (ty := ((1 - RADIUS if vy > 0 else RADIUS) - y) / vy) <= t:
            t, normal = max(0.0, ty), (0.0, 1.0)

        end_x, end_y = x + vx * t, y + vy * t
        for (left, right, top, bottom), edges in _SOLIDS:
            if (x < left and end_x < left) or (x > right and end_x > right):
                continue
            if (y < top and end_y < top) or (y > bottom and end_y > bottom):
                continue
            for ax, ay, nx, ny, length in edges:
                dx, dy = x - ax, y - ay
                speed_n = vx * nx + vy * ny
                if speed_n < 0:
                    face = (RADIUS - dx * nx - dy * ny) / speed_n
                    if -_EPS <= face <= t:
                        along = (dy + vy * face) * nx - (dx + vx * face) * ny
                        if 0 <= along <= length:
                            t, normal = max(0.0, face), (nx, ny)

                corner = _entry(dx, dy, vx, vy, speed2, RADIUS)
                if -_EPS <= corner <= t:
                    t = max(0.0, corner)
                    cx, cy = dx + vx * t, dy + vy * t
                    size = hypot(cx, cy)
                    normal = (cx / size, cy / size)

        goal = _entry(x - GOAL[0], y - GOAL[1], vx, vy, speed2, GOAL_RADIUS)
        if -_EPS <= goal <= t:
            return (x + vx * goal, y + vy * goal, vx, vy), True
        x, y = x + vx * t, y + vy * t
        if normal is None:
            return (x, y, vx * DRAG, vy * DRAG), False
        nx, ny = normal
        impulse = 2 * (vx * nx + vy * ny)
        vx, vy = vx - impulse * nx, vy - impulse * ny
        remaining -= t
    raise ArithmeticError("Too many contacts in one step")


def step(state: State, action: int) -> tuple[State, int, bool]:
    """Apply one command to a live state. The caller handles time limits."""
    if not 0 <= action < len(ACTIONS):
        raise ValueError("Unknown Pinball action")
    x, y, vx, vy = state
    ax, ay = DIRECTIONS[action]
    vx, vy = vx + ax * IMPULSE, vy + ay * IMPULSE
    speed = hypot(vx, vy)
    if speed > 1:
        vx, vy = vx / speed, vy / speed
    arrival, hit = _advance(x, y, vx, vy)
    return arrival, 10_000 if hit else (-1 if action == 4 else -5), hit
