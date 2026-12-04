#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <libraw.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <wchar.h>
#endif

#if !defined(LIBRAW_VERSION) || LIBRAW_VERSION < LIBRAW_MAKE_VERSION(0, 22, 0)
#error "LibRaw 0.22 or newer is required"
#endif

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
    char make[64];
    char model[64];
    char artist[64];
    char description[512];
    char lens_make[128];
    char lens_model[128];
    char date_time_original[20];
    float iso_speed;
    float shutter;
    float aperture;
    float focal_length;
    uint16_t focal_length_35mm;
    bool camera_wb_fallback;
};

struct decoded_raw_thumb {
    libraw_processed_image_t *image;
    const uint8_t *data;
    uint32_t data_size;
    bool is_jpeg;
    uint32_t width;
    uint32_t height;
    uint16_t colors;
    uint16_t bits;
    int flip;
    bool no_thumbnail;
};

static void copy_text(char *out, size_t capacity, const char *source, size_t source_size)
{
    size_t length = source_size < capacity ? source_size : capacity - 1;
    memcpy(out, source, length);
    out[length] = '\0';
}

static void copy_metadata(struct decoded_raw *out, const libraw_data_t *raw)
{
    copy_text(out->make, sizeof(out->make), raw->idata.make, sizeof(raw->idata.make));
    copy_text(out->model, sizeof(out->model), raw->idata.model, sizeof(raw->idata.model));
    copy_text(out->artist, sizeof(out->artist), raw->other.artist, sizeof(raw->other.artist));
    copy_text(out->description, sizeof(out->description), raw->other.desc, sizeof(raw->other.desc));
    copy_text(out->lens_make, sizeof(out->lens_make), raw->lens.LensMake, sizeof(raw->lens.LensMake));
    if (raw->lens.Lens[0] != '\0')
        copy_text(out->lens_model, sizeof(out->lens_model), raw->lens.Lens, sizeof(raw->lens.Lens));
    else
        copy_text(out->lens_model, sizeof(out->lens_model), raw->lens.makernotes.Lens,
                  sizeof(raw->lens.makernotes.Lens));
    out->iso_speed = raw->other.iso_speed;
    out->shutter = raw->other.shutter;
    out->aperture = raw->other.aperture;
    out->focal_length = raw->other.focal_len;
    out->focal_length_35mm = raw->lens.FocalLengthIn35mmFormat;

    if (raw->other.timestamp != 0) {
        struct tm utc;
#ifdef _WIN32
        bool valid = gmtime_s(&utc, &raw->other.timestamp) == 0;
#else
        bool valid = gmtime_r(&raw->other.timestamp, &utc) != NULL;
#endif
        if (valid && strftime(out->date_time_original, sizeof(out->date_time_original),
                              "%Y:%m:%d %H:%M:%S", &utc) != 19)
            out->date_time_original[0] = '\0';
    }
}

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

static const char *validate_format(libraw_data_t *raw, enum raw_format format)
{
    // LibRaw can normalize a Leica model to Panasonic, so also check the file's make.
    if ((format == RAW_DNG) != (raw->idata.dng_version != 0) ||
        (format == RAW_RW2 && (raw->idata.maker_index != LIBRAW_CAMERAMAKER_Panasonic ||
                              strcmp(raw->idata.make, "Panasonic") != 0 ||
                              raw->idata.model[0] == '\0'))) {
        return format == RAW_RW2 ? "RAW 内容与 Panasonic RW2 扩展名不符"
                                 : "RAW 内容与文件扩展名不符";
    }
    if (!is_bayer(raw))
        return "仅支持 RGB Bayer RAW（DNG、Canon CR2 或 Panasonic RW2）";
    return NULL;
}

static const char *decode_opened_raw(libraw_data_t *raw, int open_status, enum raw_format format,
                                     bool camera_wb, bool half_size, struct decoded_raw *out)
{
    const char *error = NULL;
    libraw_processed_image_t *image = NULL;
    int status = open_status;
    if (status != LIBRAW_SUCCESS)
        goto libraw_error;

    error = validate_format(raw, format);
    if (error != NULL)
        goto done;

    if (half_size) {
        raw->params.half_size = 1;
        raw->params.user_qual = 0;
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

    memset(out, 0, sizeof(*out));
    out->image = image;
    out->pixels = (const uint16_t *)image->data;
    out->width = image->width;
    out->height = image->height;
    copy_metadata(out, raw);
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

static const char *extract_opened_raw_thumb(libraw_data_t *raw, int status,
                                            enum raw_format format, struct decoded_raw_thumb *out)
{
    const char *error = NULL;
    libraw_processed_image_t *image = NULL;
    memset(out, 0, sizeof(*out));
    if (status != LIBRAW_SUCCESS)
        goto libraw_error;

    error = validate_format(raw, format);
    if (error != NULL)
        goto done;

    status = libraw_unpack_thumb(raw);
    if (status != LIBRAW_SUCCESS)
        goto libraw_error;

    image = libraw_dcraw_make_mem_thumb(raw, &status);
    if (image == NULL) {
        if (status == LIBRAW_SUCCESS) {
            error = "LibRaw 未能生成缩略图";
            goto done;
        }
        goto libraw_error;
    }

    bool is_jpeg = image->type == LIBRAW_IMAGE_JPEG;
    uint64_t size = image->data_size;
    uint64_t rgb_bytes = (uint64_t)image->width * image->height * 3 * (image->bits / 8);
    if (size == 0 || size > PTRDIFF_MAX ||
        (!is_jpeg && (image->type != LIBRAW_IMAGE_BITMAP || image->colors != 3 ||
                      (image->bits != 8 && image->bits != 16) || size != rgb_bytes))) {
        error = "LibRaw 返回了无效的缩略图";
        goto done;
    }

    out->image = image;
    out->data = image->data;
    out->data_size = image->data_size;
    out->is_jpeg = is_jpeg;
    out->width = image->width;
    out->height = image->height;
    out->colors = image->colors;
    out->bits = image->bits;
    out->flip = raw->sizes.flip;
    image = NULL;
    goto done;

libraw_error:
    if (status == LIBRAW_NO_THUMBNAIL)
        out->no_thumbnail = true;
    else
        error = libraw_strerror(status);
done:
    libraw_dcraw_clear_mem(image);
    libraw_close(raw);
    return error;
}

#ifdef _WIN32
_Static_assert(sizeof(wchar_t) == sizeof(uint16_t), "Windows wchar_t must be 16-bit");

const char *spektrafilm_decode_raw_w(const uint16_t *path, enum raw_format format, bool camera_wb,
                                     bool half_size, struct decoded_raw *out)
{
    libraw_data_t *raw = libraw_init(LIBRAW_OPTIONS_NO_DATAERR_CALLBACK);
    if (raw == NULL)
        return "无法初始化 LibRaw";
    int status = libraw_open_wfile(raw, (const wchar_t *)path);
    return decode_opened_raw(raw, status, format, camera_wb, half_size, out);
}

const char *spektrafilm_extract_raw_thumb_w(const uint16_t *path, enum raw_format format,
                                            struct decoded_raw_thumb *out)
{
    libraw_data_t *raw = libraw_init(LIBRAW_OPTIONS_NO_DATAERR_CALLBACK);
    if (raw == NULL)
        return "无法初始化 LibRaw";
    int status = libraw_open_wfile(raw, (const wchar_t *)path);
    return extract_opened_raw_thumb(raw, status, format, out);
}
#else
const char *spektrafilm_decode_raw(const char *path, enum raw_format format, bool camera_wb,
                                   bool half_size, struct decoded_raw *out)
{
    libraw_data_t *raw = libraw_init(LIBRAW_OPTIONS_NO_DATAERR_CALLBACK);
    if (raw == NULL)
        return "无法初始化 LibRaw";
    int status = libraw_open_file(raw, path);
    return decode_opened_raw(raw, status, format, camera_wb, half_size, out);
}

const char *spektrafilm_extract_raw_thumb(const char *path, enum raw_format format,
                                          struct decoded_raw_thumb *out)
{
    libraw_data_t *raw = libraw_init(LIBRAW_OPTIONS_NO_DATAERR_CALLBACK);
    if (raw == NULL)
        return "无法初始化 LibRaw";
    int status = libraw_open_file(raw, path);
    return extract_opened_raw_thumb(raw, status, format, out);
}
#endif

void spektrafilm_free_raw_image(void *image)
{
    libraw_dcraw_clear_mem((libraw_processed_image_t *)image);
}
