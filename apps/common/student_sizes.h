// The student's image sizes from a task's cameras (p15p), for dagger_app, rl_finetune_app and the
// sandbox. A student sees its cameras at half the render size (rendered at twice and
// halved: 2x supersampling). Square tasks keep the old checkpoint form (size only); a task
// with real camera shapes (openarm_drawer) writes every camera's size.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "common/vision_task.h"
#include "temper/algos/student/student_policy.h"

namespace pipeline {

// sc with the images of 's' (the student's cameras, in its order, already halved)
inline temper::StudentConfig with_images(temper::StudentConfig sc, const ImageSizes& s, const VisionTask& t) {
    if (s.cams() != sc.cams) throw std::runtime_error("with_images: one size per student camera");
    sc.cam_w.clear(), sc.cam_h.clear();
    if (s.cams() == 0) return sc;
    sc.size = s.w[0];
    sc.height = s.h[0] == s.w[0] ? 0 : s.h[0];
    if (!t.square()) sc.cam_w = s.w, sc.cam_h = s.h;
    return sc;
}

// what a student sees, per camera
inline ImageSizes student_images(const temper::StudentConfig& sc) {
    ImageSizes s;
    for (int c = 0; c < sc.cams; ++c) s.w.push_back(sc.w_of(c)), s.h.push_back(sc.h_of(c));
    return s;
}

// The camera 0 render width (image_sizes()) for a student with cameras 'ids' (sc's order):
// its images rendered at twice and halved. Throws, saying to retrain, when the task's
// cameras do not make the student's sizes (e.g. a p15j student: all cameras 16:10).
inline int render_width_for(const VisionTask& t, const temper::StudentConfig& sc, const std::vector<int>& ids,
                            const std::string& what) {
    if (int(ids.size()) != sc.cams || ids.empty()) throw std::runtime_error(what + ": its cameras do not match its sizes");
    const ImageSizes have = student_images(sc);
    const std::string retrain = what + ": trained on " + have.text() + " images (cameras";
    std::string ids_txt;
    for (int k : ids) ids_txt += " " + std::to_string(k);
    try {
        const int w = t.width_for(ids[0], 2 * sc.w_of(0));
        const ImageSizes want = t.image_sizes(w, true).half().of(ids);
        if (want == have) return w;
        throw std::runtime_error(retrain + ids_txt + "); " + t.name + "'s cameras make " + want.text() +
                                 " at that size (p15p: each camera its real shape): it must be retrained");
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        if (m.rfind(retrain, 0) == 0) throw;
        throw std::runtime_error(retrain + ids_txt + "); " + t.name + "'s cameras cannot make them (" + m +
                                 "): it must be retrained");
    }
}

}  // namespace pipeline
