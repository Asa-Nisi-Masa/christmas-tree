import math
import time

from christmas_tree.common.utils import analyze_tree_geometry, decayed_color, effect, mix


@effect(name="XZ rotation")
def xz_rotation(pixels, coords):
    g = analyze_tree_geometry(coords)
    cx, cz = g.cx, g.cz
    two_pi = 2.0 * math.pi
    pi_3 = math.pi / 3.0
    two_pi_3 = 2.0 * math.pi / 3.0
    four_pi_3 = 4.0 * math.pi / 3.0
    sector = math.pi / 6.0
    decay = 1.5
    red = (255, 0, 0)
    green = (0, 255, 0)
    blue = (0, 0, 255)

    w = 1.0
    start = time.time()
    while True:
        t = time.time() - start

        theta1 = (w * t) % two_pi
        theta2 = (w * t + sector) % two_pi

        if theta1 < pi_3:
            color = mix(red, green, theta1 / pi_3)
        elif theta1 < two_pi_3:
            color = mix(green, blue, (theta1 - pi_3) / pi_3)
        else:
            color = mix(blue, red, (theta1 - two_pi_3) / four_pi_3)

        wraps = theta2 < theta1
        for i in coords:
            x, _, z = coords[i]
            angle = math.atan2(z - cz, x - cx) % two_pi

            in_sector = (angle > theta1 or angle < theta2) if wraps else (theta1 < angle < theta2)
            pixels[i] = color if in_sector else decayed_color(pixels[i], decay)

        pixels.show()
        time.sleep(0.01)
