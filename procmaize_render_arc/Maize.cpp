#include "Maize.h"
#include "Descriptor.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static inline float radiansf(float d) { return d * float(M_PI) / 180.f; }
static inline Vect3d lerp_v3(const Vect3d& a, const Vect3d& b, float t) { return a * (1.f - t) + b * t; }
static inline float fractf(float x) { return x - std::floor(x); }

static float hashNoise(float x, float y) {
    float s = std::sin(x * 12.9898f + y * 78.233f) * 43758.5453f;
    return fractf(s) * 2.0f - 1.0f;
}

// PhenoParse G69: value noise, smooth in x (smoothstep between lattice values of hashNoise)
static float smoothNoise(float x, float y) {
    float i = std::floor(x), f = x - i;
    f = f * f * (3.0f - 2.0f * f);
    return hashNoise(i, y) + (hashNoise(i + 1.0f, y) - hashNoise(i, y)) * f;
}

static Vect3d getColor(LeafGeom::GeomType type, float t_param) {
    if (type == LeafGeom::GEOM_SHEATH) {
        float t = clampf(t_param, 0.0f, 1.0f);
        return lerp_v3(Vect3d(0.36f, 0.56f, 0.24f), Vect3d(0.46f, 0.66f, 0.32f), t);
    }
    float t = clampf(t_param, 0.0f, 1.0f);
    return lerp_v3(Vect3d(0.18f, 0.46f, 0.14f), Vect3d(0.30f, 0.62f, 0.22f), t * 0.6f);
};

static float hash_to_float_minus1_1(unsigned int seed) {
    seed = (seed ^ 61) ^ (seed >> 16);
    seed = seed + (seed << 3);
    seed = seed ^ (seed >> 4);
    seed = seed * 0x27d4eb2d;
    seed = seed ^ (seed >> 15);
    return ((float)(int)(seed & 0xFFFFFF) / (float)(0xFFFFFF / 2)) - 1.0f;
}

static std::vector<float> openUniformKnots(int nCtrl, int p) {
    int n = nCtrl - 1, m = n + p + 1; std::vector<float> U(m + 1, 0.f);
    for (int j = 0; j <= p; ++j) U[j] = 0.f;
    for (int j = m - p; j <= m; ++j) U[j] = 1.f;
    for (int j = p + 1; j <= m - p - 1; ++j) U[j] = float(j - p) / float(m - 2 * p);
    return U;
}

static std::string textureFileNameOnly(const char* path, const char* fallbackName) {
    if (!path || !*path) return fallbackName ? std::string(fallbackName) : std::string();
    return std::filesystem::path(path).filename().string();
}

static bool isStemGeom(const LeafGeom& geom) {
    return geom.type == LeafGeom::GEOM_SHEATH;
}

static bool writeGeomOBJ(std::ofstream& out, const LeafGeom& geom, const std::string& objectName, const std::string& materialName, int& vertexBase) {
    const int vertexCount = geom.rows * geom.cols;
    if (geom.rows < 2 || geom.cols < 2) return false;
    if ((int)geom.pos.size() < vertexCount || (int)geom.uv.size() < vertexCount || (int)geom.nrm.size() < vertexCount) return false;

    out << "o " << objectName << "\n";
    out << "usemtl " << materialName << "\n";
    for (int i = 0; i < vertexCount; ++i) {
        const auto& p = geom.pos[i];
        out << "v " << p.x() << " " << p.y() << " " << p.z() << "\n";
    }
    for (int i = 0; i < vertexCount; ++i) {
        const auto& uv = geom.uv[i];
        out << "vt " << uv.u << " " << uv.v << "\n";
    }
    for (int i = 0; i < vertexCount; ++i) {
        const auto& n = geom.nrm[i];
        out << "vn " << n.x() << " " << n.y() << " " << n.z() << "\n";
    }

    for (int r = 0; r < geom.rows - 1; ++r) {
        for (int c = 0; c < geom.cols - 1; ++c) {
            const int a = vertexBase + r * geom.cols + c + 1;
            const int b = vertexBase + r * geom.cols + c + 2;
            const int d = vertexBase + (r + 1) * geom.cols + c + 1;
            const int e = vertexBase + (r + 1) * geom.cols + c + 2;
            out << "f " << a << "/" << a << "/" << a << " " << b << "/" << b << "/" << b << " " << d << "/" << d << "/" << d << "\n";
            out << "f " << b << "/" << b << "/" << b << " " << e << "/" << e << "/" << e << " " << d << "/" << d << "/" << d << "\n";
        }
    }

    vertexBase += vertexCount;
    return true;
}

static int findSpan(int n, int p, float u, const std::vector<float>& U) {
    if (u >= U[n + 1]) return n;
    int low = p, high = n + 1, mid;
    while (high - low > 1) { mid = (low + high) / 2; if (u < U[mid]) high = mid; else low = mid; }
    return low;
}

struct StemBuildData {
    // stemCtrl is the spline base for the stem centerline
    std::vector<Vect3d> stemCtrl;
    std::vector<Vect3d> leafStemPos;
    std::vector<float> leafStemLen;
    std::vector<float> leafInclinations;
    float stemLength = 0.0f;
};

struct StemSampler {
    // Small wrapper that turns the discrete stem control points into a continuous radius
    const TillerDesc& tiller;
    const StemBuildData& data;
    Vect3d globalUp;

    float radiusAt(float s) const {
        float taper = std::pow(clampf(s, 0.0f, 1.0f), 1.35f);
        return std::max(0.001f, tiller.radius - tiller.stemShrink * taper);
    }

    Vect3d posAt(float t) const {
        return Maize::deBoor(t, data.stemCtrl);
    }

    Vect3d tangentAt(float t) const {
        float dt = 1.0f / std::max(2, (int)data.stemCtrl.size());
        Vect3d p0 = posAt(clampf(t - dt, 0.0f, 1.0f));
        Vect3d p1 = posAt(clampf(t + dt, 0.0f, 1.0f));
        Vect3d tan = p1 - p0;
        if (tan.Length() < 1e-6f) tan = globalUp;
        return tan.GetNormalized();
    }
};

struct BladeFrame {
    // World-space frame at the collar where a leaf exits the stem
    Vect3d sheathExitPos;
    Vect3d xAxis;
    Vect3d yAxis;
    Vect3d zAxis;
};

static Vect3d tiltPoint(const Vect3d& p, float ct, float st) {
    return { p.x() * ct - p.y() * st, p.x() * st + p.y() * ct, p.z() };
}

static StemBuildData buildStemData(const TillerDesc& td) {
    // Build the stem centerline once up front
    StemBuildData data;
    Vect3d stemPos(0.0f, 0.0f, 0.0f);
    data.stemCtrl.push_back(stemPos);

    float cumulativeInclinationDeg = 0.0f;
    float cumulativeLen = 0.0f;
    if (td.useStemCtrlOverrides && td.stemCtrlOverride.size() >= 2) {
        data.stemCtrl = td.stemCtrlOverride;
        for (size_t i = 1; i < data.stemCtrl.size(); ++i) {
            cumulativeLen += (data.stemCtrl[i] - data.stemCtrl[i - 1]).Length();
        }
        for (size_t i = 0; i < td.leaves.size(); ++i) {
            size_t ctrlIndex = std::min(i + 1, data.stemCtrl.size() - 1);
            data.leafStemPos.push_back(data.stemCtrl[ctrlIndex]);
            float len = 0.0f;
            for (size_t s = 1; s <= ctrlIndex; ++s) {
                len += (data.stemCtrl[s] - data.stemCtrl[s - 1]).Length();
            }
            data.leafStemLen.push_back(len);
            cumulativeInclinationDeg += td.leaves[i].stemInclinationDeg;
            data.leafInclinations.push_back(cumulativeInclinationDeg);
        }
    } else {
        for (const auto& leaf : td.leaves) {
            float dist = std::max(0.f, leaf.distance);
            cumulativeLen += dist;
            cumulativeInclinationDeg += leaf.stemInclinationDeg;
            float incRad = radiansf(cumulativeInclinationDeg);
            Vect3d dir(std::sin(incRad), std::cos(incRad), 0.0f);
            stemPos = stemPos + dir * dist;
            data.stemCtrl.push_back(stemPos);
            data.leafStemPos.push_back(stemPos);
            data.leafStemLen.push_back(cumulativeLen);
            data.leafInclinations.push_back(cumulativeInclinationDeg);
        }
    }

    data.stemLength = std::max(0.001f, cumulativeLen);
    return data;
}

static void applyLeafTwist(std::vector<Vect3d>& ctrl, const std::vector<Vect3d>& centerCtrl, float leafTwistDeg,
                           const std::vector<float>* sectionYawRad = nullptr) {
    if (leafTwistDeg == 0.0f || ctrl.empty()) return;
    const bool haveYaw = sectionYawRad && sectionYawRad->size() == ctrl.size();

    // Twist is applied progressively from base to tip by rotating the left/right splines around the center spline
    for (size_t i = 0; i < ctrl.size(); ++i) {
        float t = (ctrl.size() == 1) ? 1.0f : (float)i / (ctrl.size() - 1);
        float twistRad = radiansf(leafTwistDeg) * t;
        float cT = std::cos(twistRad);
        float sT = std::sin(twistRad);
        Vect3d p = ctrl[i];
        Vect3d center = centerCtrl[i];
        float yaw = haveYaw ? (*sectionYawRad)[i] : 0.0f;
        if (yaw != 0.0f) {
            // Section turned sideways by sideBend: its width axis is (cos, -sin, 0) and its
            // own radial axis (sin, cos, 0). Twist within the turned (width, vertical) plane,
            // i.e. about the turned radial axis, so the twist still spins the edges about the
            // blade rather than skewing them out of the cross-section.
            Vect3d w(std::cos(yaw), -std::sin(yaw), 0.0f);
            Vect3d f(std::sin(yaw), std::cos(yaw), 0.0f);
            Vect3d d = p - center;
            float u = d.Dot(w);
            float v = d.Dot(f);
            float z = d.z();
            float u2 = u * cT - z * sT;
            float z2 = u * sT + z * cT;
            ctrl[i] = center + w * u2 + f * v + Vect3d(0.0f, 0.0f, z2);
            continue;
        }
        float localX = p.x() - center.x();
        float localZ = p.z() - center.z();
        ctrl[i].SetX(center.x() + localX * cT - localZ * sT);
        ctrl[i].SetZ(center.z() + localX * sT + localZ * cT);
    }
}

// Sideways turn (radians) of each edge-control section, matching the order in which
// generateLeafSplines emits them: the collar section, the two interpolated base sections
// (when splinePoints > 2) and the first blade section are unturned; section i = 2..n-1 is
// turned by sideBend * i/(n-1). Empty when the leaf is not bent sideways or uses
// explicit control overrides (applyLeafTwist then keeps its original behaviour).
static std::vector<float> leafSectionYaws(const LeafDesc& L, size_t sectionCount) {
    std::vector<float> yaw;
    if (L.sideBend == 0.0f || L.splinePoints < 3 || L.useCtrlOverrides) return yaw;
    const int n = L.splinePoints;
    const size_t baseSections = 1 + 2 + 1;
    if (sectionCount != baseSections + (size_t)(n - 2)) return yaw;
    yaw.assign(sectionCount, 0.0f);
    for (int i = 2; i < n; ++i) {
        float t = (float)i / (n - 1);
        yaw[baseSections + (size_t)(i - 2)] = radiansf(L.sideBend * t);
    }
    return yaw;
}

static BladeFrame buildBladeFrame(const Vect3d& sheathExitPos, const Vect3d& stemTangent, const Vect3d& rhat) {
    // The blade frame anchors every local leaf spline to the stem
    BladeFrame frame;
    frame.sheathExitPos = sheathExitPos;
    frame.yAxis = stemTangent;
    frame.zAxis = rhat;
    frame.xAxis = frame.yAxis.Cross(frame.zAxis);
    if (frame.xAxis.Length() < 1e-6f) {
        frame.zAxis = Vect3d(0.0f, 0.0f, 1.0f);
        frame.xAxis = frame.yAxis.Cross(frame.zAxis);
    }
    frame.xAxis = frame.xAxis.GetNormalized();
    frame.zAxis = frame.xAxis.Cross(frame.yAxis).GetNormalized();
    return frame;
}

static Vect3d bladeLocalToWorld(const BladeFrame& frame, const Vect3d& pLocal) {
    return frame.sheathExitPos + frame.xAxis * pLocal.x() + frame.yAxis * pLocal.z() + frame.zAxis * pLocal.y();
}

static std::vector<Vect3d> transformSplineForViz(const std::vector<Vect3d>& localCtrl, const BladeFrame& frame, float ct, float st) {
    std::vector<Vect3d> worldCtrl;
    worldCtrl.reserve(localCtrl.size());
    for (const auto& p : localCtrl) {
        worldCtrl.push_back(tiltPoint(bladeLocalToWorld(frame, p), ct, st));
    }
    return worldCtrl;
}

static LeafGeom buildStemGeometry(const StemSampler& stemSampler, const StemBuildData& stemData, const Vect3d& globalUp, float densityV, float densityU, float stemDensityScale, float ct, float st) {
    // The stem is meshed as a tapered tube sampled along the same centerline

    LeafGeom stemGeom;
    stemGeom.type = LeafGeom::GEOM_SHEATH;

    float sheathDensityV = densityV * stemDensityScale;
    float sheathDensityU = densityU * stemDensityScale;
    stemGeom.rows = std::max(4, (int)(stemData.stemLength * sheathDensityV));
    stemGeom.cols = std::max(12, (int)std::round(sheathDensityU));

    stemGeom.pos.resize(stemGeom.rows * stemGeom.cols);
    stemGeom.col.resize(stemGeom.rows * stemGeom.cols);
    stemGeom.uv.resize(stemGeom.rows * stemGeom.cols);
    stemGeom.nrm.resize(stemGeom.rows * stemGeom.cols);

    Vect3d prevNormal(1.0f, 0.0f, 0.0f);
    for (int i = 0; i < stemGeom.rows; ++i) {
        float sStem = (stemGeom.rows == 1) ? 0.0f : (float)i / (float)(stemGeom.rows - 1);
        Vect3d pC = stemSampler.posAt(sStem);
        Vect3d tangent = stemSampler.tangentAt(sStem);
        Vect3d normal = Vect3d::Cross(globalUp, tangent);
        if (normal.Length() < 1e-6f) normal = prevNormal;
        normal = normal.GetNormalized();
        if (normal.Dot(prevNormal) < 0.0f) normal = -normal;
        prevNormal = normal;
        Vect3d binormal = tangent.Cross(normal).GetNormalized();

        float radius = stemSampler.radiusAt(sStem);
        float openAngle = 2.0f * (float)M_PI;
        for (int j = 0; j < stemGeom.cols; ++j) {
            float u01 = (stemGeom.cols == 1) ? 0.0f : (float)j / (float)(stemGeom.cols - 1);
            float angle = u01 * openAngle;
            Vect3d offset = normal * std::cos(angle) + binormal * std::sin(angle);

            int idx = i * stemGeom.cols + j;
            stemGeom.pos[idx] = tiltPoint(pC + offset * radius, ct, st);
            stemGeom.col[idx] = getColor(LeafGeom::GEOM_SHEATH, sStem);
            stemGeom.uv[idx] = { u01, 0 };
            stemGeom.nrm[idx] = tiltPoint(offset.GetNormalized(), ct, st);
        }
    }

    stemGeom.ctrlCenter.reserve(stemData.stemCtrl.size());
    for (const auto& p : stemData.stemCtrl) {
        stemGeom.ctrlCenter.push_back(tiltPoint(p, ct, st));
    }
    return stemGeom;
}

struct LeafSplineBaseState {
    // The first control section is a wrapped collar around the stem and then transitions into a normal leaf
    Vect3d currentPos;
    float baseLeftX = 0.0f;
    float baseLeftY = 0.0f;
    float baseRightX = 0.0f;
    float baseRightY = 0.0f;
};

struct LeafSectionEmitter {
    std::vector<Vect3d>& outLeft;
    std::vector<Vect3d>& outRight;
    float curlAmount = 0.0f;

    void append(float leftX, float rightX, float baseY, float baseZ, float waveOffsetL, float waveOffsetR, const Vect3d& centerP, const Vect3d& tangentHint, float yawRad = 0.0f) const {
        if (yawRad != 0.0f) {
            appendTurned(leftX, rightX, waveOffsetL, waveOffsetR, centerP, tangentHint, yawRad);
            return;
        }
        // Build one local cross-section around the center spline
        Vect3d leftP(leftX, baseY, baseZ);
        Vect3d rightP(rightX, baseY, baseZ);

        Vect3d mid = (leftP + rightP) * 0.5f;
        Vect3d recenter = centerP - mid;
        leftP = leftP + recenter;
        rightP = rightP + recenter;

        Vect3d tangent = tangentHint.GetNormalized();
        Vect3d widthAxis(1.0f, 0.0f, 0.0f);
        Vect3d normalAxis = widthAxis.Cross(tangent);
        if (normalAxis.Length() < 1e-6f) normalAxis = Vect3d(0.0f, 0.0f, 1.0f);
        normalAxis = normalAxis.GetNormalized();

        float widthShrink = 1.0f - 0.35f * std::abs(curlAmount);
        leftP.SetX(centerP.x() + (leftP.x() - centerP.x()) * widthShrink);
        rightP.SetX(centerP.x() + (rightP.x() - centerP.x()) * widthShrink);

        float curlLiftL = std::abs(leftP.x() - centerP.x()) * curlAmount;
        float curlLiftR = std::abs(rightP.x() - centerP.x()) * curlAmount;
        leftP = leftP + normalAxis * (curlLiftL + waveOffsetL);
        rightP = rightP + normalAxis * (curlLiftR + waveOffsetR);

        outLeft.push_back(leftP);
        outRight.push_back(rightP);
    }

    // PhenoParse R353: the same cross-section with the width axis turned by the
    // sideways bend (about local z), so a leaf turning sideways keeps its width.
    void appendTurned(float leftX, float rightX, float waveOffsetL, float waveOffsetR, const Vect3d& centerP, const Vect3d& tangentHint, float yawRad) const {
        Vect3d widthAxis(std::cos(yawRad), -std::sin(yawRad), 0.0f);
        float half = 0.5f * (rightX - leftX);
        Vect3d tangent = tangentHint.GetNormalized();
        Vect3d normalAxis = widthAxis.Cross(tangent);
        if (normalAxis.Length() < 1e-6f) normalAxis = Vect3d(0.0f, 0.0f, 1.0f);
        normalAxis = normalAxis.GetNormalized();
        float widthShrink = 1.0f - 0.35f * std::abs(curlAmount);
        float offset = half * widthShrink;
        float curlLift = offset * curlAmount;
        outLeft.push_back(centerP - widthAxis * offset + normalAxis * (curlLift + waveOffsetL));
        outRight.push_back(centerP + widthAxis * offset + normalAxis * (curlLift + waveOffsetR));
    }
};

static LeafSplineBaseState initializeLeafSplineBase(float stemRadiusAtExit, std::vector<Vect3d>& outCenter, std::vector<Vect3d>& outLeft, std::vector<Vect3d>& outRight) {
    // Seed the spline with one section wrapped partway around the stem
    const float sheathEndAngle = 1.5f;
    float halfAngle = (sheathEndAngle * static_cast<float>(M_PI)) * 0.5f;

    LeafSplineBaseState base;
    base.currentPos = Vect3d(0.0f, stemRadiusAtExit, 0.0f);
    base.baseLeftX = stemRadiusAtExit * std::sin(-halfAngle);
    base.baseLeftY = stemRadiusAtExit * std::cos(-halfAngle);
    base.baseRightX = stemRadiusAtExit * std::sin(halfAngle);
    base.baseRightY = stemRadiusAtExit * std::cos(halfAngle);

    outCenter.push_back(base.currentPos);
    outLeft.push_back({ base.baseLeftX, base.baseLeftY, 0.0f });
    outRight.push_back({ base.baseRightX, base.baseRightY, 0.0f });
    return base;
}

static Vect3d computeDroppedLeafDirection(const Vect3d& targetDir, float gravityFactor, float t,
                                          float droopExponent = 2.0f, float sideBendDeg = 0.0f,
                                          float breakPos = 1.0f, float breakAngleDeg = 0.0f, float hangLimitDeg = 0.0f,
                                          float hangFrom = 1.0f, float hangBlend = 0.0f, int breakNoLift = 0) {
    // droopiness is applied as a rotation in the local y/z plane
    Vect3d baseDir = targetDir.GetNormalized();
    // PhenoParse R353: t^droopExponent; the original t * t is kept bit for bit at 2
    float droopinessFactor = (droopExponent == 2.0f) ? t * t : std::pow(t, droopExponent);
    float rotAmt = radiansf(gravityFactor * droopinessFactor);
    float cy = baseDir.y();
    float cz = baseDir.z();
    Vect3d dropped = baseDir;
    dropped.SetY(cy * std::cos(rotAmt) - cz * std::sin(rotAmt));
    dropped.SetZ(cy * std::sin(rotAmt) + cz * std::cos(rotAmt));
    if (hangLimitDeg != 0.0f) {
        // PhenoParse G68: a hanging blade stops turning once it heads hangLimit degrees below horizontal (gravity
        // pulls it straight down; it does not curl back toward the stem)
        float r = std::sqrt(cy * cy + cz * cz);
        float elev = std::atan2(cz, cy) + rotAmt;
        float lo = radiansf(-hangLimitDeg);
        if (elev < lo) {
            dropped.SetY(r * std::cos(lo));
            dropped.SetZ(r * std::sin(lo));
        }
        if (t >= hangFrom) {
            if (hangBlend > 0.0f) {
                // PhenoParse G69: the blade bends over into the hang along hangBlend of its length (smoothstep),
                // from the heading the droop gives it to hangLimit below horizontal
                float s = clampf((t - hangFrom) / hangBlend, 0.0f, 1.0f);
                s = s * s * (3.0f - 2.0f * s);
                float e0 = std::atan2(dropped.z(), dropped.y());
                float e = e0 + (lo - e0) * s;
                dropped = Vect3d(0.0f, std::cos(e), std::sin(e));
            }
            else {
                // PhenoParse G68: the hanging tip (which the carved voxels lose) heads straight down; a break still wins
                dropped = Vect3d(0.0f, std::cos(lo), std::sin(lo));
            }
        }
    }
    if (breakAngleDeg != 0.0f && t >= breakPos) {
        // PhenoParse G54: a broken blade heads breakAngle degrees below horizontal past the break
        float e = radiansf(-breakAngleDeg);
        // PhenoParse G69: a break folds the blade down; it never lifts a blade already heading lower
        if (breakNoLift) e = std::min(e, std::atan2(dropped.z(), dropped.y()));
        dropped = Vect3d(0.0f, std::cos(e), std::sin(e));
    }
    if (sideBendDeg != 0.0f) {
        // PhenoParse R353: turn the heading sideways (about local z) by sideBend * t degrees
        float yaw = radiansf(sideBendDeg * t);
        float dx = dropped.x(), dy = dropped.y();
        dropped.SetX(dx * std::cos(yaw) + dy * std::sin(yaw));
        dropped.SetY(-dx * std::sin(yaw) + dy * std::cos(yaw));
    }
    return dropped.GetNormalized();
}

static void appendInterpolatedBaseSection(const LeafSplineBaseState& base, const Vect3d& centerPos, float tSeg, float halfWidth, const LeafSectionEmitter& emitter, const Vect3d& tangent, std::vector<Vect3d>& outCenter, bool appendCenter) {
    // Interpolate between the circular collar section and the flat blade
    float leftX = lerp_v3(Vect3d(base.baseLeftX, 0, 0), Vect3d(-halfWidth, 0, 0), tSeg).x();
    float rightX = lerp_v3(Vect3d(base.baseRightX, 0, 0), Vect3d(halfWidth, 0, 0), tSeg).x();
    float y = lerp_v3(Vect3d(0, base.baseLeftY, 0), Vect3d(0, centerPos.y(), 0), tSeg).y();
    if (appendCenter) outCenter.push_back(centerPos);
    emitter.append(leftX, rightX, y, centerPos.z(), 0.0f, 0.0f, centerPos, tangent);
}

static std::pair<float, float> sampleLeafWaveOffsets(const LeafDesc& leaf, float t, float currentHalfWidth, float halfWidth) {
    float tipMask = 1.0f;
    if (leaf.waveTipFrom != 0.8f) {
        // PhenoParse G69: the waves run out to waveTipFrom (the original 0.8 below, bit for bit)
        if (t > leaf.waveTipFrom) tipMask = (1.0f - t) / std::max(1.0f - leaf.waveTipFrom, 1e-3f);
        else if (t < 0.1f) tipMask = t / 0.1f;
    }
    else if (t > 0.8f) tipMask = (1.0f - t) / 0.2f;
    else if (t < 0.1f) tipMask = t / 0.1f;
    tipMask = tipMask * tipMask * tipMask;

    float baseMask = clampf((t - 0.1f) / 0.2f, 0.0f, 1.0f);
    baseMask = baseMask * baseMask * (3.0f - 2.0f * baseMask);
    float edgeMask = baseMask * tipMask;
    float widthMask = clampf(currentHalfWidth / std::max(halfWidth, 1e-6f), 0.0f, 1.0f);
    edgeMask *= (widthMask * widthMask);

    float noiseL = 0.0f;
    float noiseR = 0.0f;
    if (leaf.waveSmooth) {
        // PhenoParse G69: smooth ruffles: a sine along the blade whose amplitude varies smoothly from wave to wave
        // (the original adds per-point hash noise, which reads as a saw edge once the waves are strong)
        float cycL = t * leaf.waveLFreq * 0.25f, cycR = t * leaf.waveRFreq * 0.25f;
        if (leaf.waveLAmp > 0.0f) {
            float mod = 0.7f + 0.3f * smoothNoise(cycL, (float)leaf.id + leaf.waveLPhase);
            noiseL = std::sin(t * leaf.waveLFreq * static_cast<float>(M_PI) * 0.5f + leaf.waveLPhase) * mod * leaf.waveLAmp * edgeMask;
        }
        if (leaf.waveRAmp > 0.0f) {
            float mod = 0.7f + 0.3f * smoothNoise(cycR, (float)leaf.id + 100.0f + leaf.waveRPhase);
            noiseR = std::sin(t * leaf.waveRFreq * static_cast<float>(M_PI) * 0.5f + leaf.waveRPhase + 0.37f) * mod * (leaf.waveRAmp * 0.9f) * edgeMask;
        }
        return { noiseL, noiseR };
    }
    if (leaf.waveLAmp > 0.0f) {
        float lowFreq = std::sin(t * leaf.waveLFreq * static_cast<float>(M_PI) * 0.5f + leaf.waveLPhase);
        float highFreq = hashNoise(t * leaf.waveLFreq, (float)leaf.id + leaf.waveLPhase);
        noiseL = (0.6f * lowFreq + 0.4f * highFreq) * leaf.waveLAmp * edgeMask;
    }
    if (leaf.waveRAmp > 0.0f) {
        float lowFreq = std::sin(t * leaf.waveRFreq * static_cast<float>(M_PI) * 0.5f + leaf.waveRPhase + 0.37f);
        float highFreq = hashNoise(t * leaf.waveRFreq, (float)leaf.id + 100.0f + leaf.waveRPhase);
        noiseR = (0.55f * lowFreq + 0.45f * highFreq) * (leaf.waveRAmp * 0.9f) * edgeMask;
    }
    return { noiseL, noiseR };
}

static void finalizeLeafSplineTip(std::vector<Vect3d>& outCenter, std::vector<Vect3d>& outLeft, std::vector<Vect3d>& outRight) {
    // Force the tip to a single point
    if (outCenter.size() >= 2) {
        int preTip = (int)outCenter.size() - 2;
        Vect3d tipP = outCenter.back();
        outLeft[preTip].SetY(0.5f * (outLeft[preTip].y() + tipP.y()));
        outRight[preTip].SetY(0.5f * (outRight[preTip].y() + tipP.y()));
        outLeft[preTip].SetZ(0.5f * (outLeft[preTip].z() + tipP.z()));
        outRight[preTip].SetZ(0.5f * (outRight[preTip].z() + tipP.z()));
    }
    outLeft.back() = outCenter.back();
    outRight.back() = outCenter.back();
}

static void computeGridNormals(LeafGeom& geom) {
    for (int i = 0; i < geom.rows; ++i) {
        for (int j = 0; j < geom.cols; ++j) {
            int ip = std::min(geom.rows - 1, i + 1);
            int im = std::max(0, i - 1);
            int jp = std::min(geom.cols - 1, j + 1);
            int jm = std::max(0, j - 1);
            Vect3d dx = geom.pos[i * geom.cols + jp] - geom.pos[i * geom.cols + jm];
            Vect3d dy = geom.pos[ip * geom.cols + j] - geom.pos[im * geom.cols + j];
            geom.nrm[i * geom.cols + j] = dy.Cross(dx).GetNormalized();
        }
    }
}

static LeafGeom buildBladeGeometry(const LeafDesc& leaf, const BladeFrame& bladeFrame, const Vect3d& rhat, float globalRadius, float densityV, float densityU, float ct, float st, const std::vector<Vect3d>& localCtrlC, const std::vector<Vect3d>& localCtrlL, const std::vector<Vect3d>& localCtrlR) {
    // This converts the local left/center/right splines into the final render surface
    LeafGeom bladeGeom;
    bladeGeom.type = LeafGeom::GEOM_BLADE;
    bladeGeom.rows = std::max(6, (int)(leaf.leafLength * densityV));
    bladeGeom.cols = std::max(5, (int)(leaf.leafWidth * densityU));

    bladeGeom.pos.resize(bladeGeom.rows * bladeGeom.cols);
    bladeGeom.col.resize(bladeGeom.rows * bladeGeom.cols);
    bladeGeom.uv.resize(bladeGeom.rows * bladeGeom.cols);
    bladeGeom.nrm.resize(bladeGeom.rows * bladeGeom.cols);

    const float sheathEndAngle = 2.0f;
    float openAngle = sheathEndAngle * static_cast<float>(M_PI);
    Vect3d stemAxis = bladeFrame.yAxis.GetNormalized();
    Vect3d stemNormal = rhat - stemAxis * stemAxis.Dot(rhat);
    if (stemNormal.Length() < 1e-6f) stemNormal = bladeFrame.xAxis;
    stemNormal = stemNormal.GetNormalized();
    Vect3d stemBinormal = stemAxis.Cross(stemNormal).GetNormalized();

    float sheathOuterScale = clampf(leaf.sheathOuterScale, 1.0f, 1.6f);
    float finalRadiusAtCollar = std::max(0.001f, globalRadius * sheathOuterScale);
    // G47 render build (not the frozen engine): the sheath starts at the leaf's node and wraps upward from it,
    // as on a real plant. The frozen engine starts it max(1.5 collar radii, 4% of the leaf) below the node, so the
    // lowest leaf hung below the stem base and the youngest sat below the stem tip.
    float sheathBelowOffset = 0.0f;
    Vect3d sheathCenterPos = bladeFrame.sheathExitPos - stemAxis * sheathBelowOffset;

    float blendLength = std::max(0.001f, finalRadiusAtCollar * 2.0f);
    float approxRowLen = leaf.leafLength / (float)std::max(1, bladeGeom.rows - 1);
    blendLength = std::max(blendLength, approxRowLen * 6.0f);
    float liguleWrapLength = std::max(0.001f, finalRadiusAtCollar * std::max(0.5f, leaf.liguleWrapLengthScale));
    float liguleUnfoldPower = std::max(0.2f, leaf.liguleUnfoldSharpness);
    float sheathGrowEndFrac = clampf(0.08f, 0.04f, 0.18f);
    float unfoldStartFrac = 0.0f;
    float unfoldEndFrac = clampf(unfoldStartFrac + 0.22f, unfoldStartFrac + 0.02f, 0.99f);
    float arcLen = 0.0f;
    Vect3d prevCenter = bladeFrame.sheathExitPos;

    for (int i = 0; i < bladeGeom.rows; ++i) {
        float sBlade = (float)i / (float)(bladeGeom.rows - 1);

        Vect3d pLLocal = Maize::deBoor(sBlade, localCtrlL);
        Vect3d pCLocal = Maize::deBoor(sBlade, localCtrlC);
        Vect3d pRLocal = Maize::deBoor(sBlade, localCtrlR);
        Vect3d pL = bladeLocalToWorld(bladeFrame, pLLocal);
        Vect3d pC = bladeLocalToWorld(bladeFrame, pCLocal);
        Vect3d pR = bladeLocalToWorld(bladeFrame, pRLocal);

        if (i > 0) arcLen += (pC - prevCenter).Length();
        prevCenter = pC;
        // shapeBlend is driven by traveled arc length instead of raw row index
        // so the collar unwrap behaves similarly even when leaves have different
        // lengths or local curvature
        float shapeBlend = clampf(arcLen / blendLength, 0.f, 1.f);
        shapeBlend = 1.0f - (1.0f - shapeBlend) * (1.0f - shapeBlend);

        for (int j = 0; j < bladeGeom.cols; ++j) {
            float u01 = (float)j / (float)(bladeGeom.cols - 1);
            Vect3d splineP = (u01 < 0.5f) ? lerp_v3(pL, pC, u01 * 2.f) : lerp_v3(pC, pR, (u01 - 0.5f) * 2.f);

            float fromCenter = (u01 - 0.5f) * 2.0f;
            float curveAmt = fromCenter * fromCenter;
            float sagitta = globalRadius * (1.0f - std::cos(openAngle * 0.5f));
            float bladeDepth = 0.02f * leaf.leafWidth * curveAmt;
            float sheathDepth = sagitta * (1.0f - curveAmt);

            Vect3d sheathN = bladeFrame.zAxis;
            Vect3d bladeN = bladeFrame.yAxis;
            Vect3d finalN = lerp_v3(sheathN, bladeN, shapeBlend).GetNormalized();
            // The same blend that unwraps the collar also rotates the local
            // surface normal from the stem-facing sheath orientation into the
            // blade-facing orientation
            float displacement = lerp_v3(Vect3d(sheathDepth, 0, 0), Vect3d(bladeDepth, 0, 0), shapeBlend).x();
            splineP = splineP + finalN * displacement;

            // Midrib is a narrow Gaussian ridge centered at u=0.5. It tapers
            // out near the tip so the blade can still resolve to a point
            float midribMask = std::exp(-std::pow((u01 - 0.5f) / leaf.midribWidth, 2.0f));
            float midribTipStart = clampf(leaf.midribTipTaperStart, 0.2f, 0.98f);
            float midribTipFade = 1.0f;
            if (sBlade > midribTipStart) {
                midribTipFade = clampf((1.0f - sBlade) / std::max(0.01f, 1.0f - midribTipStart), 0.0f, 1.0f);
                midribTipFade = midribTipFade * midribTipFade * (3.0f - 2.0f * midribTipFade);
            }
            float midribHeight = (0.045f * leaf.leafWidth) * (0.35f + 0.65f * shapeBlend) * midribMask * midribTipFade;
            splineP = splineP + finalN * midribHeight;

            float surfaceNoiseFreq = std::max(0.1f, leaf.surfaceNoiseFreq);
            float surfaceNoiseAmp = std::max(0.0f, leaf.surfaceNoiseAmp);
            float surfaceNoise = hashNoise(u01 * surfaceNoiseFreq, sBlade * surfaceNoiseFreq + (float)leaf.id * 0.13f);
            float surfaceAmp = surfaceNoiseAmp * leaf.leafWidth;
            // Surface ripples avoid the midrib and fade out at the tip, which
            // keeps the silhouette cleaner than adding undulation everywhere
            float tipSurfaceMask = 1.0f;
            if (sBlade > 0.75f) {
                tipSurfaceMask = clampf((1.0f - sBlade) / 0.25f, 0.0f, 1.0f);
                tipSurfaceMask = tipSurfaceMask * tipSurfaceMask * tipSurfaceMask;
            }
            splineP = splineP + finalN * (surfaceNoise * surfaceAmp * (1.0f - 0.85f * midribMask) * tipSurfaceMask);

            float angle = (u01 - 0.5f) * openAngle;
            Vect3d offset = stemNormal * std::cos(angle) + stemBinormal * std::sin(angle);

            float growOut = 1.0f;
            if (sheathGrowEndFrac > 0.001f && sBlade < sheathGrowEndFrac) {
                growOut = clampf(sBlade / sheathGrowEndFrac, 0.0f, 1.0f);
                growOut = growOut * growOut * (3.0f - 2.0f * growOut);
            }
            float sheathRadius = globalRadius + (finalRadiusAtCollar - globalRadius) * growOut;
            Vect3d cylinderP = sheathCenterPos + offset * sheathRadius;

            // Two-stage unwrap:
            // 1. unfoldPhase uses normalized blade position
            // 2. liguleUnfold uses actual arc length from the collar
            // The product keeps the first rows attached longer on short leaves
            float unfoldPhase = 1.0f;
            if (sBlade <= unfoldStartFrac) {
                unfoldPhase = 0.0f;
            } else if (sBlade < unfoldEndFrac) {
                unfoldPhase = clampf((sBlade - unfoldStartFrac) / std::max(0.001f, unfoldEndFrac - unfoldStartFrac), 0.0f, 1.0f);
                unfoldPhase = unfoldPhase * unfoldPhase * (3.0f - 2.0f * unfoldPhase);
            }

            float liguleUnfold = clampf(arcLen / liguleWrapLength, 0.0f, 1.0f);
            liguleUnfold = std::pow(liguleUnfold, liguleUnfoldPower);
            float sheathBlend = unfoldPhase * liguleUnfold;

            Vect3d finalP = lerp_v3(cylinderP, splineP, sheathBlend);

            // While the blade is still partially wrapped, enforce a minimum
            // radius from the stem so surface noise/camber do not self-intersect
            // with the collar cylinder
            float unwrapProtect = 1.0f - sheathBlend;
            float collarProtect = clampf((unfoldEndFrac + 0.12f - sBlade) / 0.12f, 0.0f, 1.0f);
            float baseRegionProtect = clampf((0.45f - sBlade) / 0.45f, 0.0f, 1.0f);
            float protect = (std::max)(unwrapProtect, (std::max)(collarProtect, baseRegionProtect));
            if (protect > 0.001f) {
                Vect3d rel = finalP - sheathCenterPos;
                Vect3d relPerp = rel - stemAxis * rel.Dot(stemAxis);
                float relPerpLen = relPerp.Length();
                float attachRelax = 1.0f;
                if (sheathGrowEndFrac > 1e-6f && sBlade < sheathGrowEndFrac) {
                    attachRelax = clampf(sBlade / sheathGrowEndFrac, 0.0f, 1.0f);
                    attachRelax = attachRelax * attachRelax * (3.0f - 2.0f * attachRelax);
                }
                float minWrapRadius = globalRadius + (finalRadiusAtCollar - globalRadius) * ((0.55f + 0.45f * protect) * attachRelax);
                minWrapRadius = (std::max)(minWrapRadius, globalRadius * (1.0f + 0.08f * attachRelax));
                if (relPerpLen < minWrapRadius) {
                    Vect3d outDir = (relPerpLen > 1e-6f) ? (relPerp / relPerpLen) : stemNormal;
                    finalP = sheathCenterPos + stemAxis * rel.Dot(stemAxis) + outDir * minWrapRadius;
                }
            }

            int idx = i * bladeGeom.cols + j;
            bladeGeom.pos[idx] = tiltPoint(finalP, ct, st);
            Vect3d bladeColor = getColor(LeafGeom::GEOM_BLADE, sBlade);
            float midribTipFadeColor = clampf((1.0f - sBlade) / std::max(0.01f, 1.0f - midribTipStart), 0.0f, 1.0f);
            midribTipFadeColor = midribTipFadeColor * midribTipFadeColor * (3.0f - 2.0f * midribTipFadeColor);
            float midribColorBoost = 0.16f * midribMask * (0.25f + 0.75f * shapeBlend) * midribTipFadeColor;
            bladeColor = bladeColor + Vect3d(midribColorBoost, midribColorBoost, midribColorBoost * 0.9f);
            bladeColor.SetX(clampf(bladeColor.x(), 0.0f, 1.0f));
            bladeColor.SetY(clampf(bladeColor.y(), 0.0f, 1.0f));
            bladeColor.SetZ(clampf(bladeColor.z(), 0.0f, 1.0f));
            bladeGeom.col[idx] = bladeColor;

            // Compress U coordinates slightly around the midrib so textures
            // visually "tighten" over the raised center ridge
            float midribTexStrength = clampf(leaf.midribTextureStrength, 0.0f, 0.95f);
            float uvU = 0.5f + (u01 - 0.5f) * (1.0f - midribTexStrength * midribMask);
            bladeGeom.uv[idx] = { clampf(uvU, 0.0f, 1.0f), sBlade };
        }
    }

    computeGridNormals(bladeGeom);
    bladeGeom.ctrlCenter = transformSplineForViz(localCtrlC, bladeFrame, ct, st);
    bladeGeom.ctrlLeft = transformSplineForViz(localCtrlL, bladeFrame, ct, st);
    bladeGeom.ctrlRight = transformSplineForViz(localCtrlR, bladeFrame, ct, st);
    return bladeGeom;
}

static MaizeModel g_MaizeModelInstance;

namespace Maize {
    MaizeModel& getModel() { return g_MaizeModelInstance; }

    float& gMeshDensityV() { return getModel().m_densityV; }
    float& gMeshDensityU() { return getModel().m_densityU; }
    float& gStemDensityScale() { return getModel().m_stemDensityScale; }

    PlantDesc& plant() { return getModel().plant(); }
    const std::vector<LeafGeom>& leafGeoms() { return getModel().leafGeoms(); }
    void rebuildGeometry() { getModel().rebuildGeometry(); }
    int getTriangleCount() { return getModel().getTriangleCount(); }
    bool savePlantOBJ(const char* path, const char* leafTextureFullPath, const char* stemTextureFullPath, bool includeStem, bool includeLeaves, bool separateLeaves) {
        return getModel().savePlantOBJ(path, leafTextureFullPath, stemTextureFullPath, includeStem, includeLeaves, separateLeaves);
    }
    bool saveSkeletonOBJ(const char* path) { return getModel().saveSkeletonOBJ(path); }
    bool saveMTL(const char* mtlPath, const char* leafTextureFileNameOnly, const char* stemTextureFileNameOnly) { return getModel().saveMTL(mtlPath, leafTextureFileNameOnly, stemTextureFileNameOnly); }

    // Evaluate a cubic open-uniform B-spline via de Boor's algorithm
    Vect3d deBoor(float u, const std::vector<Vect3d>& P) {
        if (P.size() < 2) return P.empty() ? Vect3d() : P.front();
        if (P.size() < 4) {
            int i = (int)clampf(u * (P.size() - 1), 0, (float)P.size() - 2);
            float t = u * (P.size() - 1) - i;
            return lerp_v3(P[i], P[i + 1], t);
        }
        int p = 3; int n = (int)P.size() - 1;
        auto U = openUniformKnots((int)P.size(), p);
        int span = findSpan(n, p, u, U);
        std::vector<Vect3d> d(p + 1);
        for (int j = 0; j <= p; ++j) d[j] = P[span - p + j];
        for (int r = 1; r <= p; ++r) {
            for (int j = p; j >= r; --j) {
                float denom = U[span + 1 + j - r] - U[span - p + j];
                float a = (denom > 1e-8f) ? (u - U[span - p + j]) / denom : 0.f;
                d[j] = d[j - 1] * (1.f - a) + d[j] * a;
            }
        }
        return d[p];
    }

    void generateLeafSplines(const LeafDesc& L, float stemRadiusAtExit, std::vector<Vect3d>& outCenter, std::vector<Vect3d>& outLeft, std::vector<Vect3d>& outRight) {
        outCenter.clear(); outLeft.clear(); outRight.clear();
        if (L.splinePoints < 2) return;

        // Local leaf coordinate system:
        // x = width, y = collar wrap direction, z = forward along the centerline
        // The first sections are handled specially so the blade emerges from a
        // wrapped sheath instead of appearing as a flat ribbon from row 0
        float segmentLen = L.leafLength / (float)(L.splinePoints - 1);
        float gravityFactor = L.droopiness;
        float t_p1 = (L.splinePoints > 1) ? 1.0f / (float)(L.splinePoints - 1) : 1.0f;
        float halfWidth = L.leafWidth * 0.5f;
        LeafSectionEmitter emitter{ outLeft, outRight, clampf(L.leafCurl, -1.f, 1.f) };
        LeafSplineBaseState base = initializeLeafSplineBase(stemRadiusAtExit, outCenter, outLeft, outRight);

        Vect3d startDir(0.0f, 1.0f, 0.0f);
        Vect3d targetDir(0.0f, std::cos(radiansf(L.leafAngle)), std::sin(radiansf(L.leafAngle)));
        Vect3d currentDir = startDir;

        const bool insertExtra = L.splinePoints > 2;
        const int extraCtrlPoints = 2;
        float t_first = (L.splinePoints > 1) ? 1.0f / (L.splinePoints - 1) : 1.0f;
        Vect3d firstDir = computeDroppedLeafDirection(targetDir, gravityFactor, t_first, L.droopExponent, L.sideBend, L.breakPos, L.breakAngle, L.hangLimit, L.hangFrom, L.hangBlend, L.breakNoLift);
        Vect3d firstPos = base.currentPos + firstDir * segmentLen;

        if (insertExtra) {
            for (int k = 1; k <= extraCtrlPoints; ++k) {
                float t_seg = (float)k / (float)(extraCtrlPoints + 1);
                Vect3d interpPos = lerp_v3(base.currentPos, firstPos, t_seg);
                appendInterpolatedBaseSection(base, interpPos, t_seg, halfWidth, emitter, firstDir, outCenter, true);
            }
        }

        currentDir = firstDir;
        base.currentPos = firstPos;
        appendInterpolatedBaseSection(base, base.currentPos, 1.0f, halfWidth, emitter, firstDir, outCenter, true);

        for (int i = 2; i < L.splinePoints; ++i) {
            float t = (float)i / (L.splinePoints - 1);

            Vect3d targetStepDir = computeDroppedLeafDirection(targetDir, gravityFactor, t, L.droopExponent, L.sideBend, L.breakPos, L.breakAngle, L.hangLimit, L.hangFrom, L.hangBlend, L.breakNoLift);
            currentDir = lerp_v3(currentDir, targetStepDir, 0.5f).GetNormalized();

            base.currentPos = base.currentPos + currentDir * segmentLen;
            outCenter.push_back(base.currentPos);

            float current_halfWidth_x = halfWidth;
            float y_s = base.currentPos.y();
            float z_s = base.currentPos.z();

            if (t <= t_p1 + 0.0001f) {
                float t_seg = t / t_p1;
                float leftX = lerp_v3(Vect3d(base.baseLeftX, 0, 0), Vect3d(-halfWidth, 0, 0), t_seg).x();
                float rightX = lerp_v3(Vect3d(base.baseRightX, 0, 0), Vect3d(halfWidth, 0, 0), t_seg).x();
                y_s = lerp_v3(Vect3d(0, base.baseLeftY, 0), Vect3d(0, base.currentPos.y(), 0), t_seg).y();
                emitter.append(leftX, rightX, y_s, z_s, 0.0f, 0.0f, base.currentPos, currentDir);
            }
            else {
                float t_remap = (t - t_p1) / (1.0f - t_p1);
                float taperVal = 1.0f - std::pow(t_remap, L.widthTaper);
                current_halfWidth_x = halfWidth * taperVal;
                y_s = base.currentPos.y();

                // Waves are strongest in the mid blade and suppressed near the
                // base/tip where the mesh naturally pinches together
                auto waveOffsets = sampleLeafWaveOffsets(L, t, current_halfWidth_x, halfWidth);
                emitter.append(-current_halfWidth_x, current_halfWidth_x, y_s, z_s, waveOffsets.first, waveOffsets.second, base.currentPos, currentDir,
                               radiansf(L.sideBend * t));
            }
        }

        if (L.useCtrlOverrides && !L.ctrlCenterOverride.empty() && L.ctrlCenterOverride.size() == L.ctrlLeftOverride.size() && L.ctrlCenterOverride.size() == L.ctrlRightOverride.size()) {
            // The editor can replace the procedural spline set entirely
            outCenter = L.ctrlCenterOverride;
            outLeft = L.ctrlLeftOverride;
            outRight = L.ctrlRightOverride;
            return;
        }

        finalizeLeafSplineTip(outCenter, outLeft, outRight);
    }

    float computeLeafAzimuthDeg(const TillerDesc& tiller, int leafIndex) {
        unsigned int leafSeed = tiller.randomSeed + (unsigned int)(std::max)(0, leafIndex);
        float noiseVal = hash_to_float_minus1_1(leafSeed);
        return tiller.azimuthDeg * (float)leafIndex + (noiseVal * tiller.azimuthNoise);
    }

    std::string dirFromPath(const std::string& p) {
        size_t pos = p.find_last_of("/\\");
        return (pos == std::string::npos) ? std::string() : p.substr(0, pos);
    }

    void GeneratePlant(const PlantDesc& plantDesc, const std::string& baseFileName, const std::string& leafTexturePath, const std::string& stemTexturePath) {
        Maize::plant() = plantDesc;
        Maize::rebuildGeometry();
        std::string xmlPath = baseFileName + ".xml";
        std::string objPath = baseFileName + ".obj";
        Descriptor::savePlantXML(xmlPath.c_str());
        Maize::savePlantOBJ(objPath.c_str(), leafTexturePath.c_str(), stemTexturePath.empty() ? nullptr : stemTexturePath.c_str());
    }
}

void MaizeModel::rebuildGeometry() {
    // RebuildGeometry is the single conversion from PlantDesc to render/export meshes
    m_leafGeoms.clear();
    const Vect3d globalUp = { 0,1,0 };

    for (size_t ti = 0; ti < m_plant.tillers.size(); ++ti) {
        const auto& td = m_plant.tillers[ti];
        const float tilt = radiansf(td.alphaDeg);
        const float ct = std::cos(tilt), st = std::sin(tilt);
        StemBuildData stemData = buildStemData(td);
        StemSampler stemSampler{ td, stemData, globalUp };

        if (!stemData.leafStemPos.empty()) {
            m_leafGeoms.push_back(buildStemGeometry(stemSampler, stemData, globalUp, m_densityV, m_densityU, m_stemDensityScale, ct, st));
        }

        for (size_t li = 0; li < td.leaves.size(); ++li) {
            const auto& L = td.leaves[li];
            LeafDesc LInclined = L;
            if (li < stemData.leafInclinations.size()) {
                LInclined.stemInclinationDeg = stemData.leafInclinations[li];
            }
            float azimuthDeg = L.azimuthDeg;
            if (std::abs(azimuthDeg) < 1e-6f && (std::abs(td.azimuthDeg) > 1e-6f || std::abs(td.azimuthNoise) > 1e-6f)) {
                azimuthDeg = Maize::computeLeafAzimuthDeg(td, (int)li);
            }
            float phi = radiansf(azimuthDeg);
            Vect3d rhat = { std::cos(phi), 0.f, std::sin(phi) };

            std::vector<Vect3d> localCtrlC, localCtrlL, localCtrlR;
            float tLeaf = (stemData.stemLength > 1e-6f && li < stemData.leafStemLen.size()) ? (stemData.leafStemLen[li] / stemData.stemLength) : 0.0f;
            tLeaf = clampf(tLeaf, 0.0f, 1.0f);
            float global_radius = stemSampler.radiusAt(tLeaf);

            Maize::generateLeafSplines(LInclined, global_radius, localCtrlC, localCtrlL, localCtrlR);

            if (L.leafTwist != 0.0f && L.splinePoints > 1) {
                // Twist is applied after the local splines are built so it can
                // rotate the left/right edges around the centerline
                const std::vector<float> sectionYaw = leafSectionYaws(L, localCtrlL.size());
                applyLeafTwist(localCtrlL, localCtrlC, L.leafTwist, &sectionYaw);
                applyLeafTwist(localCtrlR, localCtrlC, L.leafTwist, &sectionYaw);
            }

            // Build a local orthonormal frame at the stem exit point so the leaf
            // spline can be transformed from leaf-local coordinates into world
            Vect3d sheath_exit_pos = (li < stemData.leafStemPos.size()) ? stemData.leafStemPos[li] : Vect3d(0.0f, 0.0f, 0.0f);
            BladeFrame bladeFrame = buildBladeFrame(sheath_exit_pos, stemSampler.tangentAt(tLeaf), rhat);

            m_leafGeoms.push_back(buildBladeGeometry(L, bladeFrame, rhat, global_radius, m_densityV, m_densityU, ct, st, localCtrlC, localCtrlL, localCtrlR));
        }
    }
}

int MaizeModel::getTriangleCount() const {
    int count = 0;
    for (const auto& geom : m_leafGeoms) {
        if (geom.rows > 1 && geom.cols > 1) count += (geom.rows - 1) * (geom.cols - 1) * 2;
    }
    return count;
}

bool MaizeModel::saveMTL(const char* mtlPath, const char* leafTextureFileNameOnly, const char* stemTextureFileNameOnly) {
    if (!mtlPath || !*mtlPath) return false;
    std::ofstream out(mtlPath, std::ios::out | std::ios::trunc);
    if (!out.is_open()) return false;

    const std::string leafTexture = (leafTextureFileNameOnly && *leafTextureFileNameOnly) ? leafTextureFileNameOnly : "maize_leaf.png";
    const std::string stemTexture = (stemTextureFileNameOnly && *stemTextureFileNameOnly) ? stemTextureFileNameOnly : "maize_stem_texture.png";

    out << "newmtl stem\n";
    out << "Ka 1.000000 1.000000 1.000000\n";
    out << "Kd 1.000000 1.000000 1.000000\n";
    out << "Ks 0.000000 0.000000 0.000000\n";
    out << "d 1.0\n";
    out << "illum 1\n";
    out << "map_Kd " << stemTexture << "\n\n";

    out << "newmtl leaf\n";
    out << "Ka 1.000000 1.000000 1.000000\n";
    out << "Kd 1.000000 1.000000 1.000000\n";
    out << "Ks 0.000000 0.000000 0.000000\n";
    out << "d 1.0\n";
    out << "illum 1\n";
    out << "map_Kd " << leafTexture << "\n";

    return (bool)out;
}

bool MaizeModel::savePlantOBJ(
    const char* path,
    const char* leafTextureFullPath,
    const char* stemTextureFullPath,
    bool includeStem,
    bool includeLeaves,
    bool separateLeaves) {
    if (!path || !*path) return false;

    const std::string leafTextureName = textureFileNameOnly(leafTextureFullPath, "maize_leaf.png");
    const std::string stemTextureName = textureFileNameOnly(stemTextureFullPath, "maize_stem_texture.png");

    if (separateLeaves) {
        std::filesystem::path outputDir(path);
        if (outputDir.extension() == ".obj") outputDir.replace_extension();
        std::error_code ec;
        std::filesystem::create_directories(outputDir, ec);
        if (!saveMTL((outputDir / "maize.mtl").string().c_str(), leafTextureName.c_str(), stemTextureName.c_str())) return false;

        int leafIndex = 0;
        int stemIndex = 0;
        bool wroteAny = false;
        for (const auto& geom : m_leafGeoms) {
            const bool stemGeom = isStemGeom(geom);
            if (stemGeom && !includeStem) continue;
            if (!stemGeom && !includeLeaves) continue;

            std::filesystem::path objPath = outputDir / (stemGeom ? ("stem_" + std::to_string(stemIndex++) + ".obj")
                                                                  : ("leaf_" + std::to_string(leafIndex++) + ".obj"));
            std::ofstream out(objPath, std::ios::out | std::ios::trunc);
            if (!out.is_open()) return false;
            out << "mtllib maize.mtl\n";
            int vertexBase = 0;
            const bool wroteGeom = writeGeomOBJ(out, geom, stemGeom ? "stem" : "leaf", stemGeom ? "stem" : "leaf", vertexBase);
            if (!wroteGeom) continue;
            wroteAny = true;
        }
        return wroteAny;
    }

    std::filesystem::path objPath(path);
    if (objPath.extension().empty()) objPath += ".obj";
    if (!objPath.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(objPath.parent_path(), ec);
    }

    std::ofstream out(objPath, std::ios::out | std::ios::trunc);
    if (!out.is_open()) return false;
    out << "mtllib maize.mtl\n";

    int vertexBase = 0;
    int leafIndex = 0;
    int stemIndex = 0;
    bool wroteAny = false;
    for (const auto& geom : m_leafGeoms) {
        const bool stemGeom = isStemGeom(geom);
        if (stemGeom && !includeStem) continue;
        if (!stemGeom && !includeLeaves) continue;
        const std::string objectName = stemGeom ? ("stem_" + std::to_string(stemIndex++)) : ("leaf_" + std::to_string(leafIndex++));
        wroteAny = writeGeomOBJ(out, geom, objectName, stemGeom ? "stem" : "leaf", vertexBase) || wroteAny;
    }
    if (!wroteAny) return false;

    return saveMTL((objPath.parent_path() / "maize.mtl").string().c_str(), leafTextureName.c_str(), stemTextureName.c_str());
}

bool MaizeModel::saveSkeletonOBJ(const char* path) const {
    if (!path || !*path) return false;

    std::filesystem::path objPath(path);
    if (objPath.extension().empty()) objPath += ".obj";
    if (!objPath.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(objPath.parent_path(), ec);
    }

    std::ofstream out(objPath, std::ios::out | std::ios::trunc);
    if (!out.is_open()) return false;

    int vertexBase = 1;
    int splineIndex = 0;
    for (const auto& geom : m_leafGeoms) {
        if (geom.ctrlCenter.size() < 2) continue;
        out << "o spline_" << splineIndex++ << "\n";
        for (const auto& p : geom.ctrlCenter) {
            out << "v " << p.x() << " " << p.y() << " " << p.z() << "\n";
        }
        out << "l";
        for (size_t i = 0; i < geom.ctrlCenter.size(); ++i) {
            out << " " << (vertexBase + (int)i);
        }
        out << "\n";
        vertexBase += (int)geom.ctrlCenter.size();
    }

    return (bool)out;
}
