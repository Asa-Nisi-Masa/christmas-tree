from christmas_tree.common.utils import analyze_tree_geometry, block_execution, effect


@effect(name="UA flag")
def ua_flag(pixels, coords):
    g = analyze_tree_geometry(coords)
    for i in coords:
        _, y, _ = coords[i]
        if y >= g.y_mid:
            pixels[i] = (0, 87, 183)
        else:
            pixels[i] = (255, 221, 0)

    pixels.show()
    block_execution()
