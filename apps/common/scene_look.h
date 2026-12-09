#pragma once
// What the cameras see besides the task (p15q): the room, the light, the colours, the
// cameras' mounts and lenses, and the camera's own image effects. Drawn per env and again
// at every new episode, so a policy trained in the sim does not lean on one exact look
// (the real robot's room, light and cameras differ from any one sim scene).
//
// ImageLook: the camera's processing of one image (CPU, in place, any size): defocus blur,
// white balance and exposure, vignetting, light flicker and sensor noise (new every frame),
// gamma, black level, saturation. The apps apply it after halving (the image the student sees),
// through CameraRig::finish.
//
// DrawerLook (openarm_drawer's DrawerRig): per env
//   - light: the main light's direction, strength and colour, the room's light, exposure,
//     with shadows (each env its own shadow map) of soft edges
//   - room: floor, ceiling, 4 walls in random colours, 2-8 furniture boxes on the floor
//     around the table (the real wrist cameras see a room, not a flat colour)
//   - colours: every mesh link's rgb gains and lift around its real colour (the table,
//     the cabinet with its drawers and handles, each marker, the arm links, the gripper
//     housing, the fingers)
//   - mounts: the head camera about +-1 cm and +-1 deg, the wrists +-2 mm and +-1 deg
//   - lenses: the head's raw ZED lens drawn as p15o; the wrists' B0495 a little
//     distorted (k1 -0.06 .. 0.02) with focal +-3 % and center +-12 px (in 960 x 600)
//   - image effects (ImageLook), head and wrists each their own
// CRUCIBLE_LOOK: random (default), nominal (one fixed look: the light fitted to Kartik's
// recordings with its shadows, plain gray walls, mild camera effects; for a clean eval), off
// (as before p15q: no room, shadows, tints or effects).
// CRUCIBLE_LOOK_SEED (default 1): the random looks' seed (env e's k-th episode: the same
// look in every run with the same seed).
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace pipeline {

struct ImageLook {
    bool on = false;
    float blur = 0.0f;                    // gaussian sigma, pixels of a 256-wide image (scaled with the width)
    float gain[3] = {1.0f, 1.0f, 1.0f};   // white balance x exposure (linear light)
    float vignette = 0.0f;                // corners (r = 1) times 1 - vignette
    float noise_read = 0.0f;              // sensor noise (linear light): sigma^2 = shot * L + read^2,
    float noise_shot = 0.0f;              //   a new pattern every frame
    float gamma = 1.0f;                   // display values: out^gamma
    float lift = 0.0f;                    // black level: lift + (1 - lift) * out
    float saturation = 1.0f;
    float flicker = 0.0f;                 // each frame's brightness times 1 +- flicker (uniform)
    uint64_t seed = 0;                    // the noise's (with the frame number)
    // In place on an RGB8 image (w x h, row 0 = top). frame: the render's number. Thread
    // safe (const; its scratch is per thread).
    void apply(uint8_t* rgb, int w, int h, uint64_t frame) const;
};

enum class LookMode { kOff, kNominal, kRandom };
LookMode look_mode();          // CRUCIBLE_LOOK
uint64_t look_seed();          // CRUCIBLE_LOOK_SEED
const char* look_name(LookMode m);

}  // namespace pipeline

#ifndef CRUCIBLE_NO_CAMERAS
#include "collect_app/stack_camera_rig.h"

namespace pipeline {

class DrawerLook {
public:
    static constexpr int kRoomQuads = 56;  // StackCameraRig::Extras::env_quads
    // The rig's extras for this look (shadows, lit quads, the room's quads)
    static StackCameraRig::Extras extras(LookMode mode);
    // rig: the drawer's (head 0, left wrist 1, ceiling 2 (unused by the real robot), right
    // wrist 3), its images w x h per camera. Draws every env's first look.
    DrawerLook(StackCameraRig& rig, int num_envs, const std::vector<int>& w, const std::vector<int>& h, LookMode mode);
    // env starts a new episode: a new look (random mode; the others stay)
    void new_episode(int env);
    // the camera effects on one of env's images (any size: the student's halved one)
    void finish(int env, int cam, uint8_t* rgb, int w, int h, uint64_t frame) const;
    LookMode mode() const { return mode_; }
    // p15r: how late env's images are, in steps (1-2: USB cameras' latency, 33-67 ms at 30 Hz;
    // an assumption: the recordings cannot show it; nominal 1.5; off 0)
    float delay(int env) const { return delay_[size_t(env)]; }
    const ImageLook& image_look(int env, int cam) const { return images_[size_t(env) * kCams + size_t(cam)]; }

private:
    static constexpr int kCams = StackCameraRig::kCameras;
    void draw(int env);
    StackCameraRig& rig_;
    int n_;
    std::vector<int> w_, h_;
    LookMode mode_;
    uint64_t seed_;
    std::vector<uint32_t> episode_;    // per env: looks drawn so far
    std::vector<float> delay_;         // per env: the images' delay (steps)
    std::vector<ImageLook> images_;    // per env and camera
    std::vector<int> link_group_;      // per mesh link: which colour group
    // lenses with their maps, shared by the envs that draw them (a map per env would be
    // big: the head's at 1280 x 720 is 7 MB)
    struct HeadLens {
        flux::Lens lens;
        StackCameraRig::LensMap map;
    };
    struct WristLens {
        flux::Lens lens;
        StackCameraRig::LensMap map1, map3;  // the left (camera 1) and right (3) wrist's
    };
    std::vector<HeadLens> head_bank_;   // empty: each env its own (off) or none (pinhole)
    std::vector<WristLens> wrist_bank_; // empty: the wrists' pinhole
};

}  // namespace pipeline
#endif
