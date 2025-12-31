


def get_token_ids_for_bounding_box(x_min, y_min, x_max, y_max, img_height, img_width):
    patch_height = img_height // 24
    patch_width = img_width // 24
    token_ids = []

    for r in range(24):
        for c in range(24):
            patch_x_min = c * patch_width
            patch_y_min = r * patch_height
            patch_x_max = patch_x_min + patch_width
            patch_y_max = patch_y_min + patch_height

            # Check if patch overlaps with bounding box
            if not (patch_x_max < x_min or patch_x_min > x_max or patch_y_max < y_min or patch_y_min > y_max):
                token_id = r * 24 + c
                token_ids.append(token_id)

    return token_ids

# Example usage
token_ids = get_token_ids_for_bounding_box(x_min=50, y_min=50, x_max=150, y_max=150, img_height=384, img_width=384)
print("Tokens within the bounding box:", token_ids)
