"""Image augmentation pipeline for synthetic OCR training data.

Applies configurable geometric transforms, color variations, noise,
and advanced degradations (elastic distortion, motion blur, bleed-through)
to rendered text images.
"""

import PIL.ImageOps
import random
import io
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw, ImageOps
from typing import Tuple


def get_contrasting_colors(cfg: dict) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Generate text/background color pair with sufficient WCAG contrast ratio.
    Args:
        cfg: 'augmentations' dict.

    Returns:
        (text_color, bg_color) as RGB tuples.
    """
    aug = cfg.get('augmentations', {})
    text_range = aug.get('text_color', [0, 80])
    bg_range = aug.get('bg_color', [200, 255])
    min_contrast = aug.get('min_contrast', 3.0)

    for _ in range(10):
        text_color = tuple(random.randint(text_range[0], text_range[1]) for _ in range(3))
        bg_color = tuple(random.randint(bg_range[0], bg_range[1]) for _ in range(3))

        def lum(c):
            c = c / 255.0
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        l1 = 0.2126 * lum(text_color[0]) + 0.7152 * lum(text_color[1]) + 0.0722 * lum(text_color[2])
        l2 = 0.2126 * lum(bg_color[0]) + 0.7152 * lum(bg_color[1]) + 0.0722 * lum(bg_color[2])
        ratio = (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

        if ratio >= min_contrast:
            return text_color, bg_color

    return (0, 0, 0), (255, 255, 255)


def apply_augmentations(image: Image.Image, cfg: dict) -> Image.Image:
    """Apply the full augmentation pipeline to a rendered text image.
    Args:
        image: Input PIL image.
        cfg: Render config dict.

    Returns:
        Augmented PIL image.
    """
    aug = cfg.get('augmentations', {})
    if not aug.get('enabled', True):
        return image

    if random.random() > aug.get('probability', 0.8):
        return image

    edge = image.getpixel((0, 0))

    # --- Geometric transforms ---

    rotation = aug.get('rotation', [-5, 5])
    if rotation and random.random() < 0.5:
        angle = random.uniform(rotation[0], rotation[1])
        image = image.rotate(angle, expand=True, fillcolor=edge)

    skew = aug.get('skew', [-0.1, 0.1])
    if skew and random.random() < 0.3:
        w, h = image.size
        skew_x = random.uniform(skew[0], skew[1])
        new_w = int(w + abs(skew_x) * h)
        offset = max(0, -skew_x * h)
        image = image.transform((new_w, h), Image.AFFINE, (1, skew_x, -offset, 0, 1, 0), fillcolor=edge)

    shear = aug.get('shear', [-0.1, 0.1])
    if shear and random.random() < 0.3:
        w, h = image.size
        s = random.uniform(shear[0], shear[1])
        new_w = int(w + abs(s) * h)
        offset = max(0, -s * h)
        image = image.transform((new_w, h), Image.AFFINE, (1, s, -offset, 0, 1, 0), fillcolor=edge)

    perspective = aug.get('perspective', 0.02)
    if perspective and random.random() < 0.2:
        w, h = image.size
        d = perspective * min(w, h)
        coeffs = [random.uniform(-d, d) for _ in range(8)]
        try:
            image = image.transform(image.size, Image.PERSPECTIVE,
                (1 + coeffs[0]/w, coeffs[1]/h, coeffs[2],
                 coeffs[3]/w, 1 + coeffs[4]/h, coeffs[5],
                 coeffs[6]/w/h, coeffs[7]/w/h), fillcolor=edge)
        except Exception:
            pass

    # --- Color / brightness ---

    brightness = aug.get('brightness', [0.8, 1.2])
    if brightness and random.random() < 0.4:
        factor = random.uniform(brightness[0], brightness[1])
        image = ImageEnhance.Brightness(image).enhance(factor)

    contrast = aug.get('contrast', [0.8, 1.2])
    if contrast and random.random() < 0.4:
        factor = random.uniform(contrast[0], contrast[1])
        image = ImageEnhance.Contrast(image).enhance(factor)

    # --- Morphological ---

    erosion = aug.get('erosion', True)
    if erosion and random.random() < 0.15:
        erosion_strength = aug.get('erosion_strength', 0.5)
        eroded = image.filter(ImageFilter.MinFilter(3))
        image = Image.blend(image, eroded, erosion_strength)

    dilation = aug.get('dilation', True)
    if dilation and random.random() < 0.15:
        dilation_strength = aug.get('dilation_strength', 0.5)
        dilated = image.filter(ImageFilter.MaxFilter(3))
        image = Image.blend(image, dilated, dilation_strength)

    # --- Noise ---

    noise_range = aug.get('gaussian_noise', [0.01, 0.05])
    if noise_range and random.random() < 0.3:
        arr = np.array(image, dtype=np.float32)
        std = random.uniform(noise_range[0], noise_range[1]) * 255
        noise = np.random.normal(0, std, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        image = Image.fromarray(arr)

    sp_range = aug.get('salt_pepper', [0.01, 0.03])
    if sp_range and random.random() < 0.2:
        arr = np.array(image)
        amount = random.uniform(sp_range[0], sp_range[1])
        num_salt = int(amount * 0.5 * arr.size / 3)
        coords = [np.random.randint(0, i, num_salt) for i in arr.shape[:2]]
        arr[coords[0], coords[1]] = 255
        num_pepper = int(amount * 0.5 * arr.size / 3)
        coords = [np.random.randint(0, i, num_pepper) for i in arr.shape[:2]]
        arr[coords[0], coords[1]] = 0
        image = Image.fromarray(arr)

    # --- Blur ---

    blur_range = aug.get('blur', [1, 3])
    if blur_range and random.random() < 0.2:
        kernel = random.randint(blur_range[0], blur_range[1])
        if kernel % 2 == 0:
            kernel += 1
        image = image.filter(ImageFilter.GaussianBlur(radius=kernel / 2))

    # --- JPEG compression artifacts ---

    jpeg_quality = aug.get('jpeg_artifacts', [50, 90])
    if jpeg_quality and random.random() < 0.2:
        quality = random.randint(jpeg_quality[0], jpeg_quality[1])
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        image = Image.open(buffer).convert('RGB')

    # --- Shadow ---

    shadow = aug.get('shadow', True)
    if shadow and random.random() < 0.1:
        w, h = image.size
        shadow_img = Image.new('L', (w, h), 255)
        shadow_draw = ImageDraw.Draw(shadow_img)
        if random.random() < 0.5:
            for i in range(w // 3):
                opacity = int(200 * (1 - i / (w / 3)))
                shadow_draw.line([(i, 0), (i, h)], fill=255 - opacity)
        else:
            for i in range(h // 2):
                opacity = int(150 * (1 - i / (h / 2)))
                shadow_draw.line([(0, i), (w, i)], fill=255 - opacity)
        image = Image.composite(image, Image.new('RGB', (w, h), (0, 0, 0)), shadow_img)


    # --- Inversion ---
    inversion = aug.get('inversion', True)
    if inversion and random.random() < 0.3:
        image = ImageOps.invert(image)

    # --- Advanced degradations (requires OpenCV + SciPy) ---

    try:
        import cv2
        from scipy.ndimage import map_coordinates, gaussian_filter
        has_advanced = True
    except ImportError:
        has_advanced = False

    if has_advanced:
        img_cv = np.array(image.convert("RGB"))
        h, w = img_cv.shape[:2]

        # Elastic distortion
        elastic = aug.get('elastic_distortion', [2.0, 5.0])
        if elastic and random.random() < 0.2:
            alpha = random.uniform(elastic[0], elastic[1]) * w
            sigma = alpha * random.uniform(0.05, 0.1)

            dx = gaussian_filter((np.random.rand(h, w) * 2 - 1), sigma, mode="constant", cval=0) * alpha
            dy = gaussian_filter((np.random.rand(h, w) * 2 - 1), sigma, mode="constant", cval=0) * alpha

            x, y = np.meshgrid(np.arange(w), np.arange(h))
            indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

            for i in range(3):
                img_cv[:, :, i] = map_coordinates(img_cv[:, :, i], indices, order=1, mode='reflect').reshape(h, w)

        # Localized shadow (Gaussian blob)
        localized_shadow = aug.get('localized_shadow', True)
        if localized_shadow and random.random() < 0.15:
            y_c, x_c = random.randint(0, h), random.randint(0, w)
            radius = random.randint(min(h, w) // 4, min(h, w) // 2)
            y, x = np.ogrid[-y_c:h - y_c, -x_c:w - x_c]
            mask = np.exp(-(x * x + y * y) / (2. * radius * radius))
            bloom_intensity = random.uniform(0.4, 0.8)
            mask = 1.0 - (mask * bloom_intensity)
            img_cv = (img_cv * mask[..., np.newaxis]).clip(0, 255).astype(np.uint8)

        # Motion blur
        motion_blur_range = aug.get('motion_blur', [2, 5])
        if motion_blur_range and random.random() < 0.2:
            kernel_size = random.randint(motion_blur_range[0], motion_blur_range[1])
            if kernel_size % 2 == 0:
                kernel_size += 1

            kernel = np.zeros((kernel_size, kernel_size))
            angle = random.uniform(0, 180)
            M = cv2.getRotationMatrix2D((kernel_size // 2, kernel_size // 2), angle, 1)
            kernel[kernel_size // 2, :] = 1
            kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
            kernel = kernel / np.sum(kernel)
            img_cv = cv2.filter2D(img_cv, -1, kernel)

        # Bleed-through (simulates ink from reverse side)
        bleed_through = aug.get('bleed_through', True)
        if bleed_through and random.random() < 0.15:
            bleed_img = cv2.flip(img_cv, 1)
            bleed_img = cv2.GaussianBlur(bleed_img, (15, 15), 0)
            opacity = random.uniform(0.1, 0.25)
            img_cv = cv2.addWeighted(img_cv, 1.0, bleed_img, opacity, 0)

        image = Image.fromarray(img_cv)

    return image