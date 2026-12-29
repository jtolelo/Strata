// The kept-conversation (slot) bookkeeping that needs no GPU: a slot's .meta file (identity, size, tokens, checkpoint
// positions) and the choice of which kept conversation a prompt continues, and from where.  The engine's serve loop
// (ds4_main.cpp) uses these; tests/dsv41/slot_test.cpp checks them alone.
//
// Slot .meta layout (little endian), "DS4META2":
//   u64 magic, u64 identity length, identity bytes, u64 .bin bytes, u64 token count, i32 tokens[],
//   u64 checkpoint count (0..19), i64 checkpoints[], u64 magic
// A conversation that holds pictures is "DS4META3": after the checkpoints, u64 picture count (1..4096), then per picture
// i64 start, u64 span length, u64 hash of its size and pixels.  One without pictures keeps the older layout.
// The magic at both ends and the .bin size make a half-written or foreign file refused, never read.
#pragma once

#include "ds4_marks.hpp"   // kMarksMax

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace strata::ds4::slotmeta {

constexpr uint64_t kMagic = 0x324154454d345344ull;      // "DS4META2"
constexpr uint64_t kMagicPics = 0x334154454d345344ull;  // "DS4META3"
constexpr uint64_t kPicsMax = 4096;                     // (read_pics' own limit)

// A picture the state holds: every position of its span carries the same image token, so the tokens alone do not say
// which picture it is.
struct PicRef {
    int64_t start = 0;
    uint64_t len = 0, hash = 0;
    bool operator==(const PicRef& o) const { return start == o.start && hash == o.hash; }
};

// The tokens two conversations share, `c` of them equal, once their pictures count: up to the span of the first picture
// only one of them has (another picture at that place, or none).
inline size_t pics_common(size_t c, const std::vector<PicRef>& a, const std::vector<PicRef>& b) {
    const auto cut = [&c](const std::vector<PicRef>& v, const std::vector<PicRef>& other) {
        for (const PicRef& q : v)
            if ((size_t) q.start < c && std::find(other.begin(), other.end(), q) == other.end()) c = (size_t) q.start;
    };
    cut(a, b);
    cut(b, a);
    return c;
}

// Written under a temporary name and renamed over `path` (an interrupted write leaves no half file).
inline bool write(const std::string& path, const std::string& identity, const std::vector<int32_t>& toks,
                  uint64_t bytes, const std::vector<int64_t>& cks, const std::vector<PicRef>& pics = {}) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        const uint64_t il = identity.size(), nt = toks.size(), nc = cks.size(), np = pics.size();
        const uint64_t magic = np > 0 ? kMagicPics : kMagic;
        f.write((const char*) &magic, 8);
        f.write((const char*) &il, 8);
        f.write(identity.data(), (std::streamsize) il);
        f.write((const char*) &bytes, 8);
        f.write((const char*) &nt, 8);
        f.write((const char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t)));
        f.write((const char*) &nc, 8);
        f.write((const char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t)));
        if (np > 0) f.write((const char*) &np, 8);
        for (const PicRef& q : pics) {
            f.write((const char*) &q.start, 8);
            f.write((const char*) &q.len, 8);
            f.write((const char*) &q.hash, 8);
        }
        f.write((const char*) &magic, 8);
        f.flush();
        if (!f) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

// false: foreign (another identity), damaged, cut short, or not plausible (no tokens, more than max_ctx, a checkpoint or a
// picture outside the tokens).
inline bool read(const std::string& path, const std::string& identity, int64_t max_ctx, std::vector<int32_t>& toks,
                 uint64_t& bytes, std::vector<int64_t>& cks, std::vector<PicRef>& pics) {
    pics.clear();
    std::ifstream f(path, std::ios::binary);
    uint64_t m0 = 0, il = 0, nt = 0, nc = 0, m1 = 0;
    if (!f.read((char*) &m0, 8) || (m0 != kMagic && m0 != kMagicPics) || !f.read((char*) &il, 8) || il != identity.size()) return false;
    std::string id(il, '\0');
    if (!f.read(id.data(), (std::streamsize) il) || id != identity) return false;
    if (!f.read((char*) &bytes, 8) || !f.read((char*) &nt, 8) || nt == 0 || nt > (uint64_t) max_ctx) return false;
    toks.resize(nt);
    if (!f.read((char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t))) || !f.read((char*) &nc, 8) || nc > 3 + (uint64_t) kMarksMax)
        return false;
    cks.resize(nc);
    if (!f.read((char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t)))) return false;
    if (m0 == kMagicPics) {
        uint64_t np = 0;
        if (!f.read((char*) &np, 8) || np == 0 || np > kPicsMax) return false;
        pics.resize(np);
        for (PicRef& q : pics)
            if (!f.read((char*) &q.start, 8) || !f.read((char*) &q.len, 8) || !f.read((char*) &q.hash, 8) || q.start < 0 ||
                q.len == 0 || q.len > nt || (uint64_t) q.start > nt - q.len)
                return false;
    }
    if (!f.read((char*) &m1, 8) || m1 != m0) return false;
    for (int64_t c : cks)
        if (c <= 0 || (uint64_t) c > nt) return false;
    return true;
}

// The kept conversation `prompt` continues the furthest, and where: *len is the number of the slot's tokens that are
// the prompt's (0: none).  A conversation the prompt continues whole comes back whole (len == its size); one the prompt
// leaves part way - a retried prompt, a history re-rendered without the earlier reasoning - comes back at its latest
// checkpoint the prompt still agrees with.  Only a match longer than `floor` (what the model itself can go back to)
// counts.  The last prompt token is never covered (a prompt always reads its last token).  Ties keep the earlier slot.
// A slot's pictures and the prompt's (`want`) must be the same ones at the same places as far as the slot is used.
struct Cand {
    const std::vector<int32_t>* tokens;
    const std::vector<int64_t>* cks;
    const std::vector<PicRef>* pics = nullptr;   // (null: none)
};
inline size_t pick(const std::vector<Cand>& slots, const std::vector<int>& prompt, size_t floor, size_t* len,
                   const std::vector<PicRef>& want = {}) {
    static const std::vector<PicRef> none;
    *len = 0;
    if (prompt.size() < 2) return SIZE_MAX;
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < slots.size(); ++i) {
        const std::vector<int32_t>& t = *slots[i].tokens;
        const size_t lim = std::min(t.size(), prompt.size() - 1);
        size_t c = 0;
        while (c < lim && t[c] == prompt[c]) ++c;
        c = pics_common(c, slots[i].pics != nullptr ? *slots[i].pics : none, want);
        size_t u = c == t.size() ? c : 0;
        if (u == 0)
            for (int64_t k : *slots[i].cks)
                if ((size_t) k <= c && (size_t) k > u) u = (size_t) k;
        if (u > *len && u > floor) {
            best = i;
            *len = u;
        }
    }
    return best;
}

// Where a kept conversation goes on in a prompt that left it at token c: the first run of 32 kept tokens past c found
// again in the prompt past c (at most 64 places of the conversation are tried).  A message made shorter, longer or taken
// out leaves such a run; another conversation behind the same start does not.  false: none.
inline bool goes_on(const std::vector<int32_t>& kept, const std::vector<int>& prompt, size_t c, size_t* kept_at,
                    size_t* prompt_at) {
    constexpr size_t kRun = 32;
    if (c >= prompt.size() || kept.size() < c + kRun) return false;
    const size_t step = std::max(kRun, (kept.size() - c) / 64);
    for (size_t k = c; k + kRun <= kept.size(); k += step) {
        const auto it = std::search(prompt.begin() + (std::ptrdiff_t) c, prompt.end(), kept.begin() + (std::ptrdiff_t) k,
                                    kept.begin() + (std::ptrdiff_t) (k + kRun));
        if (it == prompt.end()) continue;
        *kept_at = k;
        *prompt_at = (size_t) (it - prompt.begin());
        return true;
    }
    return false;
}

}  // namespace strata::ds4::slotmeta
