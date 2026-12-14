// ablit_build_v2: build an ABLT v2 artifact (ablit.bin) from a DeepSeek-V4.1 checkpoint + OpenUncensored edit.safetensors.
//
//   ablit_build_v2 --ckpt DIR --edit EDIT.safetensors --out DIR/ablit.bin
//
// Reads one layer at a time (tiny RAM footprint), computes:
//   - per-layer orthonormal basis B_L [2][5120]
//   - per-layer strengths s_attn[40], s_shexp[40]
//   - exact per-row norm-preserving scales g_attn[40][5120] and g_shexp[40][5120]: ||W_i|| / ||W'_i||
//   - exact P_shexp[40][2][2304] = B_L^T W_{2,L} for decode shared-expert delta
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "common/check.h"
#include "weights/safetensors.h"

namespace {

constexpr int kDim = 5120;
constexpr int kLayers = 40;
constexpr int kRank = 2;
constexpr int kInter = 2304;
constexpr int kWobCols = 8192;

static float g_e4m3_lut[256];
static float g_ue8m0_lut[256];

void init_luts() {
  for (int b = 0; b < 256; ++b) {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    if (e == 15 && m == 7) {
      g_e4m3_lut[b] = 0.f;
    } else {
      float v = (e == 0) ? std::ldexp((float)m / 8.0f, -6) : std::ldexp(1.0f + (float)m / 8.0f, e - 7);
      g_e4m3_lut[b] = s ? -v : v;
    }
    if (b == 0) {
      g_ue8m0_lut[b] = 0.f;
    } else {
      uint32_t bits = (uint32_t)b << 23;
      float f;
      std::memcpy(&f, &bits, 4);
      g_ue8m0_lut[b] = f;
    }
  }
}

void read_slice(const std::string& path, uint64_t offset, uint64_t bytes, void* dst) {
  std::ifstream in(path, std::ios::binary);
  if (!in) die("ablit_build_v2: cannot open %s", path.c_str());
  in.seekg((std::streamoff)offset, std::ios::beg);
  if (!in.read(static_cast<char*>(dst), (std::streamsize)bytes))
    die("ablit_build_v2: short read on %s at %llu (+%llu)", path.c_str(), (unsigned long long)offset,
        (unsigned long long)bytes);
}

struct EditFile {
  std::string path;
  uint64_t base = 0;
  dsw::Json hdr;

  static EditFile open(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) die("ablit_build_v2: cannot open %s", p.c_str());
    uint64_t hlen = 0;
    if (!in.read(reinterpret_cast<char*>(&hlen), 8)) die("ablit_build_v2: short edit header");
    std::string raw(hlen, '\0');
    if (!in.read(raw.data(), (std::streamsize)hlen)) die("ablit_build_v2: short edit json");
    return EditFile{p, 8 + hlen, dsw::Json::parse(raw)};
  }

  bool has(const std::string& name) const { return hdr.get(name) != nullptr; }

  void read_f32(const std::string& name, float* dst, size_t count) const {
    const dsw::Json* entry = hdr.get(name);
    if (!entry) die("ablit_build_v2: edit missing %s", name.c_str());
    const dsw::Json* dt = entry->get("dtype");
    const dsw::Json* off = entry->get("data_offsets");
    if (!dt || dt->s != "F32" || !off || off->arr.size() != 2)
      die("ablit_build_v2: bad entry %s", name.c_str());
    const uint64_t a = (uint64_t)off->arr[0].i, b = (uint64_t)off->arr[1].i;
    if (b - a != count * 4)
      die("ablit_build_v2: %s size mismatch (%llu vs %zu)", name.c_str(), (unsigned long long)(b - a), count * 4);
    read_slice(path, base + a, count * 4, dst);
  }
};

// Dequantise FP8 e4m3 [M, N] with 32x32 ue8m0 block scales [M/32, N/32] into float32 [M, N].
void load_dequant_fp8(const dsw::Checkpoint& ckpt, const std::string& prefix, int M, int N, std::vector<float>& out) {
  const auto& wt = ckpt.at(prefix + ".weight");
  const auto& st = ckpt.at(prefix + ".scale");
  if (wt.dtype != "F8_E4M3" || st.dtype != "F8_E8M0")
    die("ablit_build_v2: %s unexpected dtypes (%s, %s)", prefix.c_str(), wt.dtype.c_str(), st.dtype.c_str());
  if (wt.shape.size() != 2 || (int)wt.shape[0] != M || (int)wt.shape[1] != N)
    die("ablit_build_v2: %s bad weight shape", prefix.c_str());
  const int sm = M / 32, sn = N / 32;
  if (st.shape.size() != 2 || (int)st.shape[0] != sm || (int)st.shape[1] != sn)
    die("ablit_build_v2: %s bad scale shape", prefix.c_str());
  std::vector<uint8_t> wraw((size_t)M * N), sraw((size_t)sm * sn);
  read_slice(ckpt.shards[wt.shard], wt.offset, wraw.size(), wraw.data());
  read_slice(ckpt.shards[st.shard], st.offset, sraw.size(), sraw.data());
  out.resize((size_t)M * N);
  for (int i = 0; i < M; ++i) {
    const uint8_t* wrow = wraw.data() + (size_t)i * N;
    const uint8_t* srow = sraw.data() + (size_t)(i >> 5) * sn;
    float* orow = out.data() + (size_t)i * N;
    for (int jb = 0; jb < sn; ++jb) {
      const float sc = g_ue8m0_lut[srow[jb]];
      const int j0 = jb << 5;
      for (int k = 0; k < 32; ++k) orow[j0 + k] = g_e4m3_lut[wrow[j0 + k]] * sc;
    }
  }
}

// Given W [M, N], orthonormal B = (b0[M], b1[M]), strength s:
//   P = B^T W  [2, N]
//   W' = W - s * B * P
//   g[i] = ||W_i||_2 / ||W'_i||_2   (row-norm preserving)
void compute_np_and_proj(const float* W, int M, int N, const float* b0, const float* b1, float s,
                         float* g_out, float* p0_out, float* p1_out,
                         double* max_g_dev, double* mean_g_dev) {
  std::vector<double> p0(N, 0.0), p1(N, 0.0);
  for (int i = 0; i < M; ++i) {
    const double bi0 = b0[i], bi1 = b1[i];
    const float* wrow = W + (size_t)i * N;
    for (int j = 0; j < N; ++j) {
      const double w = wrow[j];
      p0[j] += bi0 * w;
      p1[j] += bi1 * w;
    }
  }
  if (p0_out && p1_out) {
    for (int j = 0; j < N; ++j) {
      p0_out[j] = (float)p0[j];
      p1_out[j] = (float)p1[j];
    }
  }
  double maxd = 0.0, sumd = 0.0;
  for (int i = 0; i < M; ++i) {
    const double c0 = (double)s * b0[i], c1 = (double)s * b1[i];
    const float* wrow = W + (size_t)i * N;
    double n0 = 0.0, n1 = 0.0;
    for (int j = 0; j < N; ++j) {
      const double w = wrow[j];
      const double wp = w - c0 * p0[j] - c1 * p1[j];
      n0 += w * w;
      n1 += wp * wp;
    }
    const float g = (n1 > 1e-30 && n0 > 1e-30) ? (float)std::sqrt(n0 / n1) : 1.0f;
    g_out[i] = g;
    const double d = std::fabs((double)g - 1.0);
    if (d > maxd) maxd = d;
    sumd += d;
  }
  *max_g_dev = maxd;
  *mean_g_dev = sumd / M;
}

}  // namespace

int main(int argc, char** argv) {
  std::string ckpt_dir, edit_path, out_path;
  float scale = 1.0f;
  bool use_np = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt_dir = argv[++i];
    else if (a == "--edit" && i + 1 < argc) edit_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--scale" && i + 1 < argc) scale = std::stof(argv[++i]);
    else if (a == "--no-np") use_np = false;
    else die("usage: ablit_build_v2 --ckpt DIR --edit EDIT.safetensors --out ABLIT.bin [--scale S] [--no-np]");
  }
  if (ckpt_dir.empty() || edit_path.empty() || out_path.empty())
    die("usage: ablit_build_v2 --ckpt DIR --edit EDIT.safetensors --out ABLIT.bin [--scale S] [--no-np]");

  init_luts();
  const auto ckpt = dsw::Checkpoint::open(ckpt_dir);
  const auto edit = EditFile::open(edit_path);

  std::vector<float> basis((size_t)kLayers * kRank * kDim, 0.f);
  std::vector<float> s_attn(kLayers, 0.f), s_shexp(kLayers, 0.f);
  std::vector<float> g_attn((size_t)kLayers * kDim, 1.f);
  std::vector<float> g_shexp((size_t)kLayers * kDim, 1.f);
  std::vector<float> p_shexp((size_t)kLayers * kRank * kInter, 0.f);

  std::vector<float> tmp_b(kDim * kRank), W;
  double worst_attn_g = 0.0, worst_sh_g = 0.0;
  double sum_attn_g = 0.0, sum_sh_g = 0.0;
  int n_attn = 0, n_sh = 0;

  for (int L = 0; L < kLayers; ++L) {
    edit.read_f32("basis.layer" + std::to_string(L), tmp_b.data(), (size_t)kDim * kRank);
    float* b0 = basis.data() + ((size_t)L * kRank + 0) * kDim;
    float* b1 = basis.data() + ((size_t)L * kRank + 1) * kDim;
    // edit.safetensors stores basis.layerL as [5120, 2] row-major -> transpose to [2, 5120]
    for (int i = 0; i < kDim; ++i) {
      b0[i] = tmp_b[2 * i + 0];
      b1[i] = tmp_b[2 * i + 1];
    }
    const std::string sa_key = "strength.layer" + std::to_string(L) + ".attn.wo_b";
    if (edit.has(sa_key)) {
      edit.read_f32(sa_key, &s_attn[L], 1);
      s_attn[L] *= scale;
      if (s_attn[L] != 0.f) {
        if (use_np) {
          load_dequant_fp8(ckpt, "layers." + std::to_string(L) + ".attn.wo_b", kDim, kWobCols, W);
          double md = 0.0, avg = 0.0;
          compute_np_and_proj(W.data(), kDim, kWobCols, b0, b1, s_attn[L],
                              g_attn.data() + (size_t)L * kDim, nullptr, nullptr, &md, &avg);
          if (md > worst_attn_g) worst_attn_g = md;
          sum_attn_g += avg;
          std::printf("L%02d wo_b  s=%.4f  max|g-1|=%.5f  mean|g-1|=%.5f\n", L, s_attn[L], md, avg);
        } else {
          std::printf("L%02d wo_b  s=%.4f  (np=false)\n", L, s_attn[L]);
        }
        n_attn++;
      }
    }
    const std::string ss_key = "strength.layer" + std::to_string(L) + ".ffn.shared_experts.w2";
    if (edit.has(ss_key)) {
      edit.read_f32(ss_key, &s_shexp[L], 1);
      s_shexp[L] *= scale;
      if (s_shexp[L] != 0.f) {
        load_dequant_fp8(ckpt, "layers." + std::to_string(L) + ".ffn.shared_experts.w2", kDim, kInter, W);
        double md = 0.0, avg = 0.0;
        float* p0 = p_shexp.data() + ((size_t)L * kRank + 0) * kInter;
        float* p1 = p_shexp.data() + ((size_t)L * kRank + 1) * kInter;
        compute_np_and_proj(W.data(), kDim, kInter, b0, b1, s_shexp[L],
                            g_shexp.data() + (size_t)L * kDim, p0, p1, &md, &avg);
        if (md > worst_sh_g) worst_sh_g = md;
        sum_sh_g += avg;
        n_sh++;
        std::printf("L%02d shexp s=%.4f  (%s max|g-1|=%.5f)\n", L, s_shexp[L], use_np ? "np=true" : "np=false", md);
      }
    }
  }

  const std::string tmp = out_path + ".tmp";
  FILE* fp = std::fopen(tmp.c_str(), "wb");
  if (!fp) die("ablit_build_v2: cannot write %s", tmp.c_str());
  const char magic[4] = {'A', 'B', 'L', 'T'};
  const uint32_t aflags = use_np ? 7u : 4u;
  const uint32_t hdr[7] = {2u, (uint32_t)kDim, (uint32_t)kLayers, (uint32_t)kRank, (uint32_t)kInter, aflags, 0u};
  bool ok = std::fwrite(magic, 1, 4, fp) == 4 && std::fwrite(hdr, 4, 7, fp) == 7 &&
            std::fwrite(basis.data(), 4, basis.size(), fp) == basis.size() &&
            std::fwrite(s_attn.data(), 4, s_attn.size(), fp) == s_attn.size() &&
            std::fwrite(s_shexp.data(), 4, s_shexp.size(), fp) == s_shexp.size();
  if (ok && use_np)
    ok = std::fwrite(g_attn.data(), 4, g_attn.size(), fp) == g_attn.size() &&
         std::fwrite(g_shexp.data(), 4, g_shexp.size(), fp) == g_shexp.size();
  if (ok) ok = std::fwrite(p_shexp.data(), 4, p_shexp.size(), fp) == p_shexp.size();
  if (!ok)
    die("ablit_build_v2: write failed");
  std::fclose(fp);
  if (std::rename(tmp.c_str(), out_path.c_str()) != 0) die("ablit_build_v2: rename failed");

  std::printf("Wrote %s (ABLT v2): wo_b=%d layers (worst|g-1|=%.5f mean=%.5f), shexp=%d layers (worst|g-1|=%.5f mean=%.5f)\n",
              out_path.c_str(), n_attn, worst_attn_g, n_attn ? sum_attn_g / n_attn : 0.0,
              n_sh, worst_sh_g, n_sh ? sum_sh_g / n_sh : 0.0);
  return 0;
}
