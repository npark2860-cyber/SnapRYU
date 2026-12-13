// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// bak112: the FSR4 RCAS fragment pass of the image path: vulkan_fsr4_npu_rcas.frag reading the history
// image post wrote (texelFetch) instead of the history buffer. Same math, marker and optional masking.

#version 450

layout(set = 0, binding = 0) uniform sampler2D u_hist;

layout(push_constant) uniform PushConstants {
    uint os_w;         // +0
    uint os_h;         // +4
    float exposure;    // +8
    float rcas_atten;  // +12 exp2(-sharpening_stops), matches FsrRcasCon
    uint marker;       // +16 diagnostic (SNAPRYU_FSR4_DIAG_CYCLE): 0 none, 1 red, 2 yellow, 3 green square at the top left
    uint mask_bad;     // +20 bak111 WORKAROUND (SNAPRYU_FSR4_MASK_BAD): 1 = replace history samples post cannot produce
    uint hdr_unmap;    // +24 bak116: 1 = the output back to scene light, c = t / (1 - max(t)) (mulr's hdr_map inverted)
} pc;

layout(location = 0) out vec4 frag_color;

const float FSR_RCAS_LIMIT = 0.25 - 1.0 / 16.0;

vec3 removeMuLaw(vec3 rgb) {
    return max((exp(8.51788 * rgb) - vec3(1.0)) / 150.0, vec3(0.0));
}

vec3 loadMu(int x, int y) {
    return texelFetch(u_hist, ivec2(x, y), 0).rgb;
}

// bak111 WORKAROUND, not a root fix: post writes mu-law values of at most 0.1174*log(151) = 0.589, so
// a history sample above 0.62, negative, NaN or Inf was not written by post (4 KB page runs of foreign
// data seen by the bak107/108 probe). Such a sample is replaced by the nearest valid one in the same
// column (up to 12 rows each way: one run spans at most about two rows); none valid: black.
bool validMu(vec3 m) {
    return !(any(isnan(m)) || any(isinf(m)) || any(greaterThan(m, vec3(0.62))) ||
             any(lessThan(m, vec3(-1e-3))));
}

vec3 loadTap(ivec2 p, float inv_exp) {
    ivec2 q = ivec2(clamp(p.x, 0, int(pc.os_w) - 1), clamp(p.y, 0, int(pc.os_h) - 1));
    vec3 mu = loadMu(q.x, q.y);
    if (pc.mask_bad != 0u && !validMu(mu)) {
        vec3 found = vec3(0.0);
        for (int d = 1; d <= 12; ++d) {
            int ya = q.y - d;
            int yb = q.y + d;
            if (ya >= 0) {
                vec3 m = loadMu(q.x, ya);
                if (validMu(m)) { found = m; break; }
            }
            if (yb < int(pc.os_h)) {
                vec3 m = loadMu(q.x, yb);
                if (validMu(m)) { found = m; break; }
            }
        }
        mu = found;
    }
    mu = max(mu, vec3(0.0));
    return clamp(removeMuLaw(mu) * inv_exp, vec3(0.0), vec3(64000.0));
}

void main() {
    float inv_exp = 1.0 / max(pc.exposure, 1e-6);
    ivec2 sp = ivec2(gl_FragCoord.xy);

    vec3 b = loadTap(sp + ivec2(0, -1), inv_exp);
    vec3 d = loadTap(sp + ivec2(-1, 0), inv_exp);
    vec3 e = loadTap(sp, inv_exp);
    vec3 f = loadTap(sp + ivec2(1, 0), inv_exp);
    vec3 h = loadTap(sp + ivec2(0, 1), inv_exp);

    float bL = b.b * 0.5 + (b.r * 0.5 + b.g);
    float dL = d.b * 0.5 + (d.r * 0.5 + d.g);
    float eL = e.b * 0.5 + (e.r * 0.5 + e.g);
    float fL = f.b * 0.5 + (f.r * 0.5 + f.g);
    float hL = h.b * 0.5 + (h.r * 0.5 + h.g);

    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    float lmin = min(min(bL, min(dL, eL)), min(fL, hL));
    float lmax = max(max(bL, max(dL, eL)), max(fL, hL));
    nz = clamp(abs(nz) / max(lmax - lmin, 1e-9), 0.0, 1.0);
    nz = -0.5 * nz + 1.0;

    vec3 mn4 = min(min(b, min(d, f)), h);
    vec3 mx4 = max(max(b, max(d, f)), h);
    vec3 peak = max(vec3(1.0), max(mx4, e));

    float lll = clamp(eL / max(min(min(bL, dL), min(fL, hL)), 1e-9), 0.0, 1.0);
    vec3 hitMin = mn4 / max(4.0 * mx4, vec3(1e-9)) * lll;

    vec3 den4 = 4.0 * mn4 - 4.0 * peak;
    vec3 strip = step(abs(den4), vec3(1e-7));
    vec3 hitMax = (peak - mx4) / (den4 - strip * vec3(1e-9));
    hitMax = mix(hitMax, vec3(-1e9), strip);

    vec3 lobe3 = max(-hitMin, hitMax);
    float lobe = max(-FSR_RCAS_LIMIT, min(max(max(lobe3.r, lobe3.g), lobe3.b), 0.0));
    lobe *= pc.rcas_atten * nz;

    vec3 fc = (lobe * (b + d + h + f) + e) / (4.0 * lobe + 1.0);
    fc = clamp(fc, vec3(0.0), peak);

    if (pc.marker != 0u && sp.x < 48 && sp.y < 48) {
        fc = pc.marker == 1u ? vec3(1.0, 0.0, 0.0) : pc.marker == 2u ? vec3(1.0, 1.0, 0.0) : vec3(0.0, 1.0, 0.0);
    }
    if (pc.hdr_unmap != 0u) {
        fc = clamp(fc, vec3(0.0), vec3(1.0 - 1.0 / 4096.0));   // at most 4095 times the scene light's unit after unmapping
        fc = fc / (1.0 - max(fc.r, max(fc.g, fc.b)));
    }
    frag_color = vec4(fc, 1.0);
}
