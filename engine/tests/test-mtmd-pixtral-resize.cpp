// Pixtral longest-edge preprocessing with the Mistral image processor rules (round half to even before
// alignment, cv2.INTER_CUBIC on float pixels), checked against values computed with Python and OpenCV.

#include "clip-model.h"
#include "mtmd-image.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

static int failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        failures++;
    }
}

int main() {
    clip_hparams hp;
    hp.image_longest_edge    = 1540;
    hp.patch_size            = 14;
    hp.n_merge               = 2;
    hp.image_round_half_even = true;
    hp.image_resize_algo     = RESIZE_ALGO_BICUBIC_OPENCV;
    hp.set_limit_image_tokens(0, 55 * 55);

    auto target = [&](int w, int h) {
        return mtmd_image_preprocessor_longest_edge::get_target_size(hp, {w, h});
    };
    check(target(2000, 110).width == 1540, "long edge fits 1540");
    check(target(2000, 110).height == 112, "round 84.7 up before alignment");
    check(target(3080, 169).height == 84, "round 84.5 to even before alignment");
    check(target(4000, 1).height == 28, "thin image keeps one merged patch");
    check(target(100, 50).width == 112 && target(100, 50).height == 56, "small image aligns up without upscaling");

    // without round-half-even the existing ceil-aligned rule applies unchanged
    clip_hparams legacy = hp;
    legacy.image_round_half_even = false;
    check(mtmd_image_preprocessor_longest_edge::get_target_size(legacy, {2000, 110}).height == 112,
          "existing longest-edge rule");

    // cv2.resize(checkerboard, (4, 4), interpolation=cv2.INTER_CUBIC) on float32 red channel
    clip_image_u8 img;
    img.nx = 2;
    img.ny = 2;
    img.buf.assign(12, 0);
    img.buf[3 * 1] = 255; // (1, 0)
    img.buf[3 * 2] = 255; // (0, 1)
    clip_image_f32 out;
    mtmd_image_preprocessor_longest_edge::resize_bicubic_opencv(img, out, {4, 4});
    const float expected[] = {-0.23318481f, 0.16888428f, 0.83111572f, 1.23318481f};
    check(out.nx == 4 && out.ny == 4 && out.buf.size() == 48, "output size");
    for (int x = 0; x < 4; ++x) {
        check(std::fabs(out.buf[3 * x] - expected[x]) < 1e-6f, "red row 0 matches cv2");
        check(out.buf[3 * x + 1] == 0.0f, "green stays zero");
    }

    if (failures == 0) {
        std::printf("pixtral resize: OK\n");
    }
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
