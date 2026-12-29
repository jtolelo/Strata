// The kept conversations' .meta file and the choice of the one a prompt continues, with and without pictures (no GPU).
#include "ds4_slotmeta.hpp"

#include <cstdio>
#include <string>

using namespace strata::ds4::slotmeta;
static int g_fail = 0;
#define CHECK(c, what)                                                    \
    do {                                                                  \
        const bool ok_ = (c);                                             \
        std::printf("%s %s\n", ok_ ? "  ok  " : "FAILED", what);          \
        if (!ok_) ++g_fail;                                               \
    } while (0)

int main() {
    const std::string dir = std::filesystem::temp_directory_path().string(), p = dir + "/ds4_slotmeta_test.meta";
    const int I = 999;   // (the image token: the same for every picture)
    std::vector<int32_t> t = {1, 2, 3, I, I, I, 4, 5, 6, 7, I, I, 8, 9};
    const std::vector<int64_t> cks = {2, 8};
    const std::vector<PicRef> pics = {{3, 3, 11}, {10, 2, 22}};
    std::vector<int32_t> rt;
    std::vector<int64_t> rc;
    std::vector<PicRef> rp;
    uint64_t rb = 0;

    CHECK(write(p, "id", t, 77, cks) && read(p, "id", 100, rt, rb, rc, rp) && rt == t && rb == 77 && rc == cks && rp.empty(),
          "text: written and read back");
    const auto size2 = std::filesystem::file_size(p);
    CHECK(size2 == 8 + 8 + 2 + 8 + 8 + t.size() * 4 + 8 + cks.size() * 8 + 8, "text: the older layout");
    CHECK(write(p, "id", t, 77, cks, pics) && read(p, "id", 100, rt, rb, rc, rp) && rt == t && rc == cks && rp.size() == 2 &&
              rp[0].start == 3 && rp[0].len == 3 && rp[0].hash == 11 && rp[1].start == 10 && rp[1].len == 2 && rp[1].hash == 22,
          "pictures: written and read back");
    CHECK(!read(p, "other", 100, rt, rb, rc, rp), "another model's is refused");
    std::filesystem::resize_file(p, std::filesystem::file_size(p) - 8);
    CHECK(!read(p, "id", 100, rt, rb, rc, rp), "one cut short is refused");
    CHECK(write(p, "id", t, 77, cks, {{12, 3, 1}}) && !read(p, "id", 100, rt, rb, rc, rp), "a span past the tokens is refused");
    CHECK(write(p, "id", t, 77, cks, {{-1, 3, 1}}) && !read(p, "id", 100, rt, rb, rc, rp), "a negative start is refused");
    CHECK(write(p, "id", t, 77, cks, {{0, ~0ull, 1}}) && !read(p, "id", 100, rt, rb, rc, rp), "an endless span is refused");
    std::filesystem::remove(p);

    std::vector<int> prompt(t.begin(), t.end());
    prompt.push_back(10);
    size_t len = 0;
    const std::vector<Cand> with = {{&t, &cks, &pics}}, text = {{&t, &cks, nullptr}};
    CHECK(pick(with, prompt, 0, &len, pics) == 0 && len == t.size(), "the same pictures: the whole conversation");
    CHECK(pick(with, prompt, 0, &len, {{3, 3, 11}, {10, 2, 23}}) == 0 && len == 8, "the second changed: the checkpoint before it");
    CHECK(pick(with, prompt, 0, &len, {{3, 3, 12}, {10, 2, 22}}) == 0 && len == 2, "the first changed: the checkpoint before it");
    CHECK(pick(with, prompt, 2, &len, {{3, 3, 12}, {10, 2, 22}}) == SIZE_MAX && len == 0, "no more than the model has: none");
    CHECK(pick(with, prompt, 0, &len) == 0 && len == 2, "a prompt without pictures: up to the first");
    CHECK(pick(text, prompt, 0, &len, pics) == 0 && len == 2, "a conversation without them, a prompt with: up to the first");
    CHECK(pick(text, prompt, 0, &len) == 0 && len == t.size(), "no pictures on either side: as before");
    CHECK(pics_common(3, pics, {}) == 3 && pics_common(4, pics, {}) == 3, "a picture counts from its first token");
    std::vector<int> grown = prompt;
    grown.insert(grown.end(), {I, I, 11});
    CHECK(pick(with, grown, 0, &len, {{3, 3, 11}, {10, 2, 22}, {15, 2, 33}}) == 0 && len == t.size(),
          "a new picture in the new message: the whole conversation");
    std::printf(g_fail ? "FAILED: %d\n" : "ds4_slotmeta_test: ALL PASS\n", g_fail);
    return g_fail != 0;
}
