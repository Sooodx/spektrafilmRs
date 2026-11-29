#include <libraw.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Matches RawFormat in raw.rs.
enum raw_format {
    RAW_DNG = 0,
    RAW_CR2 = 1,
    RAW_RW2 = 2,
};

// The FFI exposes only this view. LibRaw types stay in C and use the installed headers.
struct decoded_raw {
    libraw_processed_image_t *image;
    const uint16_t *pixels;
    uint32_t width;
    uint32_t height;
    char model[64];
    bool camera_wb_fallback;
};

static bool is_bayer(libraw_data_t *raw)
{
    if (raw->idata.filters <= 1000 || raw->idata.colors != 3)
        return false;

    char tile[4];
    unsigned red = 0, green = 0, blue = 0;
    // LibRaw encodes CFA patterns up to 8 rows by 2 columns in filters.
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 2; ++col) {
            char channel = raw->idata.cdesc[libraw_COLOR(raw, row, col)];
            int index = (row % 2) * 2 + col;
            if (row < 2) {
                tile[index] = channel;
                red += channel == 'R';
                green += channel == 'G';
                blue += channel == 'B';
            } else if (channel != tile[index]) {
                return false;
            }
        }
    }
    return red == 1 && green == 2 && blue == 1 &&
           ((tile[0] == 'G') == (tile[3] == 'G'));
}

static bool has_camera_wb(const float mul[4])
{
    // A zero second-green multiplier is valid: LibRaw uses the first green.
    for (int channel = 0; channel < 4; ++channel) {
        if (!isfinite(mul[channel]) ||
            !(mul[channel] > 0.00001f || (channel == 3 && mul[channel] == 0.0f)))
            return false;
    }
    return true;
}

const char *spektrafilm_decode_raw(const char *path, enum raw_format format, bool camera_wb,
                                  struct decoded_raw *out)
{
    libraw_data_t *raw = libraw_init(LIBRAW_OPTIONS_NO_DATAERR_CALLBACK);
    if (raw == NULL)
        return "无法初始化 LibRaw";

    const char *error = NULL;
    libraw_processed_image_t *image = NULL;
    int status = libraw_open_file(raw, path);
    if (status != LIBRAW_SUCCESS)
        goto libraw_error;

    // LibRaw can normalize a Leica model to Panasonic, so also check the file's make.
    if ((format == RAW_DNG) != (raw->idata.dng_version != 0) ||
        (format == RAW_RW2 && (raw->idata.maker_index != LIBRAW_CAMERAMAKER_Panasonic ||
                              strcmp(raw->idata.make, "Panasonic") != 0 ||
                              raw->idata.model[0] == '\0'))) {
        error = format == RAW_RW2 ? "RAW 内容与 Panasonic RW2 扩展名不符"
                                  : "RAW 内容与文件扩展名不符";
        goto done;
    }
    if (!is_bayer(raw)) {
        error = "仅支持 RGB Bayer RAW（DNG、Canon CR2 或 Panasonic RW2）";
        goto done;
    }

    status = libraw_unpack(raw);
    if (status != LIBRAW_SUCCESS)
        goto libraw_error;

    raw->params.use_camera_wb = camera_wb && has_camera_wb(raw->color.cam_mul);
    raw->params.use_auto_wb = 0;
    raw->params.output_color = 6; // LibRaw ACES (AP0)
    raw->params.output_bps = 16;
    raw->params.no_auto_bright = 1;
    raw->params.gamm[0] = raw->params.gamm[1] = 1.0;
    raw->params.adjust_maximum_thr = 0.75f; // rawpy default for sensor saturation

    status = libraw_dcraw_process(raw);
    if (status != LIBRAW_SUCCESS)
        goto libraw_error;

    image = libraw_dcraw_make_mem_image(raw, &status);
    if (image == NULL) {
        if (status == LIBRAW_SUCCESS) {
            error = "LibRaw 未能生成图像";
            goto done;
        }
        goto libraw_error;
    }

    // This is the orientation-adjusted, tightly packed, native-endian bitmap.
    _Static_assert(offsetof(libraw_processed_image_t, data) % _Alignof(uint16_t) == 0,
                   "LibRaw bitmap samples must be aligned");
    uint64_t bytes = (uint64_t)image->width * image->height * 3 * sizeof(uint16_t);
    if (image->type != LIBRAW_IMAGE_BITMAP || image->colors != 3 || image->bits != 16 ||
        bytes == 0 || bytes != image->data_size || bytes > PTRDIFF_MAX) {
        error = "LibRaw 返回了无效的 16 位 RGB 图像";
        goto done;
    }

    out->image = image;
    out->pixels = (const uint16_t *)image->data;
    out->width = image->width;
    out->height = image->height;
    memcpy(out->model, raw->idata.model, sizeof(out->model));
    out->model[sizeof(out->model) - 1] = '\0';
    out->camera_wb_fallback = camera_wb && !raw->params.use_camera_wb;
    image = NULL;
    goto done;

libraw_error:
    error = libraw_strerror(status);
done:
    libraw_dcraw_clear_mem(image);
    libraw_close(raw);
    return error;
}
