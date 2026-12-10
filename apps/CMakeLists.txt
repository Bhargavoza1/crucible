# p15y: the camera images on the GPU (common/gpu_look.cu), for dagger_app and
# rl_finetune_app --gpu_images (a library: the apps' C++ warning flags are not nvcc's)
if(CRUCIBLE_HAS_CUDA)
  add_library(gpu_look STATIC common/gpu_look.cu)
  target_include_directories(gpu_look PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(gpu_look PUBLIC CUDA::cudart)
  target_compile_options(gpu_look PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CRUCIBLE_CUDA_FLAGS}>)
endif()

# rl_train_app builds and runs with BUILD_FLUX=OFF (headless only).
add_executable(rl_train_app rl_train_app/main.cpp)
target_link_libraries(rl_train_app PRIVATE forge)
if(TARGET temper)
  target_link_libraries(rl_train_app PRIVATE temper)
  target_compile_definitions(rl_train_app PRIVATE CRUCIBLE_HAS_TEMPER=1)
endif()
target_compile_definitions(rl_train_app PRIVATE CRUCIBLE_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")
target_compile_options(rl_train_app PRIVATE ${CRUCIBLE_CXX_WARNINGS})
if(BUILD_FLUX)
  # --viz: live view of training (train_viewer.cpp). Without flux, rl_train_app builds
  # and runs headless only.
  target_sources(rl_train_app PRIVATE rl_train_app/train_viewer.cpp)
  target_link_libraries(rl_train_app PRIVATE flux)
  target_compile_definitions(rl_train_app PRIVATE CRUCIBLE_HAS_FLUX=1)
endif()

# record_app: records a task's scripted expert into a demonstration file (Phase 9b).
# The vision tasks (apps/common/vision_task) are its source of task rules; without flux it
# builds them without cameras (CRUCIBLE_NO_CAMERAS).
add_executable(record_app record_app/main.cpp common/vision_task.cpp common/scene_look.cpp)
target_include_directories(record_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)  # openarm_stack: frames compressed as they come
target_link_libraries(record_app PRIVATE forge Threads::Threads ZLIB::ZLIB)
target_compile_definitions(record_app PRIVATE CRUCIBLE_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")
target_compile_options(record_app PRIVATE ${CRUCIBLE_CXX_WARNINGS})
if(BUILD_FLUX)
  # --images: camera images with flux's offscreen BatchCamera (Phase 9c)
  target_sources(record_app PRIVATE record_app/camera_rig.cpp record_app/openarm_camera_rig.cpp
                 record_app/stack_camera_rig.cpp)
  target_link_libraries(record_app PRIVATE flux)
  target_compile_definitions(record_app PRIVATE CRUCIBLE_HAS_FLUX=1)
  target_compile_options(record_app PRIVATE -Wno-missing-field-initializers)
else()
  target_compile_definitions(record_app PRIVATE CRUCIBLE_NO_CAMERAS=1)
endif()

# replay_app (p15r): the real robot's recorded targets through the sim's openarm_drawer (CPU)
add_executable(replay_app replay_app/main.cpp)
target_link_libraries(replay_app PRIVATE forge)
target_compile_definitions(replay_app PRIVATE CRUCIBLE_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")
target_compile_options(replay_app PRIVATE ${CRUCIBLE_CXX_WARNINGS})

# bc_train_app: behavior cloning for panda_pick (Phase 9d). Needs temper with cuDNN
# (Conv2d); the closed-loop test with camera images also needs flux.
if(TARGET temper)
  get_target_property(_temper_defs temper INTERFACE_COMPILE_DEFINITIONS)
  if(_temper_defs MATCHES "TEMPER_HAS_CUDNN")
    add_executable(bc_train_app bc_train_app/main.cpp)
    target_link_libraries(bc_train_app PRIVATE forge temper)
    target_compile_definitions(bc_train_app PRIVATE CRUCIBLE_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")
    target_compile_options(bc_train_app PRIVATE ${CRUCIBLE_CXX_WARNINGS})
    if(BUILD_FLUX)
      target_sources(bc_train_app PRIVATE record_app/camera_rig.cpp)
      target_include_directories(bc_train_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})  # common/camera_share.h
      target_link_libraries(bc_train_app PRIVATE flux)
      target_compile_definitions(bc_train_app PRIVATE CRUCIBLE_HAS_FLUX=1)
      target_compile_options(bc_train_app PRIVATE -Wno-missing-field-initializers)
    endif()
  else()
    message(STATUS "bc_train_app: off (needs cuDNN for Conv2d)")
  endif()
endif()

# act_train_app: ACT (Phase 13: ResNet-18 + CVAE + transformer, temper/act) trained in the
# engine from record_app's demo files. Headless; needs temper with cuDNN.
if(TARGET temper)
  get_target_property(_temper_defs4 temper INTERFACE_COMPILE_DEFINITIONS)
  if(_temper_defs4 MATCHES "TEMPER_HAS_CUDNN")
    add_executable(act_train_app act_train_app/main.cpp act_train_app/act_data.cpp common/vision_task.cpp common/scene_look.cpp)
    target_include_directories(act_train_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(act_train_app PRIVATE forge temper Threads::Threads)
    target_compile_definitions(act_train_app PRIVATE CRUCIBLE_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets"
                                                     CRUCIBLE_NO_CAMERAS=1)
    target_compile_options(act_train_app PRIVATE ${CRUCIBLE_CXX_WARNINGS})
    message(STATUS "act_train_app: on")
  else()
    message(STATUS "act_train_app: off (needs cuDNN)")
  endif()
endif()

# vla_eval_app: the small VLA (tools/vla_train.py --onnx) in panda_pick_color, and with --task
# openarm_pick_place tools/vla_openarm.py's in the OpenArm Cell, through ONNX Runtime
# (Phases 9e, 10). Needs flux (cameras) and ONNX Runtime: download a release
# (onnxruntime-linux-x64-<version>.tgz, or -gpu- for --device cuda), unpack it and
# configure with -DONNXRUNTIME_DIR=/path/to/onnxruntime-linux-x64-<version>.
set(ONNXRUNTIME_DIR "" CACHE PATH "Unpacked ONNX Runtime release (include/, lib/) for vla_eval_app")
if(BUILD_FLUX AND ONNXRUNTIME_DIR)
  find_path(ORT_INCLUDE onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_DIR}/include" NO_DEFAULT_PATH)
  find_library(ORT_LIB onnxruntime PATHS "${ONNXRUNTIME_DIR}/lib" NO_DEFAULT_PATH)
  if(ORT_INCLUDE AND ORT_LIB)
    add_executable(vla_eval_app vla_eval_app/main.cpp vla_eval_app/vision.cpp common/vision_task.cpp common/scene_look.cpp record_app/camera_rig.cpp
      record_app/openarm_camera_rig.cpp record_app/stack_camera_rig.cpp)
    target_include_directories(vla_eval_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_include_directories(vla_eval_app SYSTEM PRIVATE ${ORT_INCLUDE})
    target_link_libraries(vla_eval_app PRIVATE forge flux ${ORT_LIB})
    target_compile_definitions(vla_eval_app PRIVATE CRUCIBLE_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")
    target_compile_options(vla_eval_app PRIVATE ${CRUCIBLE_CXX_WARNINGS} -Wno-missing-field-initializers)
    set_target_properties(vla_eval_app PROPERTIES BUILD_RPATH "${ONNXRUNTIME_DIR}/lib")
    message(STATUS "vla_eval_app: on (ONNX Runtime ${ONNXRUNTIME_DIR})")
    # vla_eval_app --vla FILE (Phase 12): the VLA on temper (GPU, no ONNX Runtime). Needs temper
    # with cuDNN (TEMPER_HAS_CUDNN comes with it).
    if(TARGET temper)
      get_target_property(_temper_defs1 temper INTERFACE_COMPILE_DEFINITIONS)
      if(_temper_defs1 MATCHES "TEMPER_HAS_CUDNN")
        target_link_libraries(vla_eval_app PRIVATE temper)
        message(STATUS "vla_eval_app: --vla (temper) on")
      endif()
    endif()
    # dagger_app: the OpenArm VLA (teacher) distilled into the CNN + GRU student
    # (Phase 10). Also needs temper with cuDNN.
    if(TARGET temper)
      get_target_property(_temper_defs2 temper INTERFACE_COMPILE_DEFINITIONS)
      if(_temper_defs2 MATCHES "TEMPER_HAS_CUDNN")
        add_executable(dagger_app dagger_app/main.cpp common/vision_task.cpp common/scene_look.cpp record_app/openarm_camera_rig.cpp
                       record_app/stack_camera_rig.cpp common/rig_gpu.cpp)
        target_include_directories(dagger_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_include_directories(dagger_app SYSTEM PRIVATE ${ORT_INCLUDE})
        target_link_libraries(dagger_app PRIVATE forge flux temper gpu_look ${ORT_LIB} Threads::Threads)
        target_compile_definitions(dagger_app PRIVATE CRUCIBLE_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")
        target_compile_options(dagger_app PRIVATE ${CRUCIBLE_CXX_WARNINGS} -Wno-missing-field-initializers)
        set_target_properties(dagger_app PROPERTIES BUILD_RPATH "${ONNXRUNTIME_DIR}/lib")
        message(STATUS "dagger_app: on")
      endif()
    endif()
  else()
    message(WARNING "vla_eval_app: no ONNX Runtime in ${ONNXRUNTIME_DIR} (need include/onnxruntime_cxx_api.h, lib/libonnxruntime.so)")
  endif()
elseif(BUILD_FLUX)
  message(STATUS "vla_eval_app: off (configure with -DONNXRUNTIME_DIR=... to build it)")
endif()

if(BUILD_FLUX)
  add_executable(sandbox_app
    sandbox_app/main.cpp
    sandbox_app/viewer.cpp
    sandbox_app/particle_scene.cpp
    sandbox_app/robot_scene.cpp
    sandbox_app/task_scene.cpp
    sandbox_app/grasp_scene.cpp
    sandbox_app/vision_policy.cpp
    common/vision_task.cpp common/scene_look.cpp
    record_app/openarm_camera_rig.cpp
    record_app/stack_camera_rig.cpp)
  target_include_directories(sandbox_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_definitions(sandbox_app PRIVATE CRUCIBLE_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")
  target_link_libraries(sandbox_app PRIVATE forge flux)
  if(TARGET temper)
    target_link_libraries(sandbox_app PRIVATE temper)
    target_compile_definitions(sandbox_app PRIVATE CRUCIBLE_HAS_TEMPER=1)
    get_target_property(_temper_defs3 temper INTERFACE_COMPILE_DEFINITIONS)
    if(_temper_defs3 MATCHES "TEMPER_HAS_CUDNN")  # --student: the CNN + GRU student
      target_compile_definitions(sandbox_app PRIVATE CRUCIBLE_HAS_STUDENT=1)
      # rl_finetune_app: PPO fine-tuning of the OpenArm student (Phase 10c; openarm_stack: Phase 11)
      add_executable(rl_finetune_app rl_finetune_app/main.cpp common/vision_task.cpp common/scene_look.cpp record_app/openarm_camera_rig.cpp
                     record_app/stack_camera_rig.cpp common/rig_gpu.cpp)
      target_include_directories(rl_finetune_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
      target_link_libraries(rl_finetune_app PRIVATE forge flux temper gpu_look Threads::Threads)
      target_compile_definitions(rl_finetune_app PRIVATE CRUCIBLE_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")
      target_compile_options(rl_finetune_app PRIVATE ${CRUCIBLE_CXX_WARNINGS} -Wno-missing-field-initializers)
      message(STATUS "rl_finetune_app: on")
      # vla_rl_finetune_app: ReinFlow PPO fine-tuning of the OpenArm VLA on temper (Phase 12)
      add_executable(vla_rl_finetune_app vla_rl_finetune_app/main.cpp common/vision_task.cpp common/scene_look.cpp record_app/openarm_camera_rig.cpp
                     record_app/stack_camera_rig.cpp)
      target_include_directories(vla_rl_finetune_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
      target_link_libraries(vla_rl_finetune_app PRIVATE forge flux temper Threads::Threads)
      target_compile_definitions(vla_rl_finetune_app PRIVATE CRUCIBLE_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")
      target_compile_options(vla_rl_finetune_app PRIVATE ${CRUCIBLE_CXX_WARNINGS} -Wno-missing-field-initializers)
      message(STATUS "vla_rl_finetune_app: on")
    endif()
  endif()
  if(ORT_INCLUDE AND ORT_LIB)  # --vla: ONNX Runtime
    target_include_directories(sandbox_app SYSTEM PRIVATE ${ORT_INCLUDE})
    target_link_libraries(sandbox_app PRIVATE ${ORT_LIB})
    target_compile_definitions(sandbox_app PRIVATE CRUCIBLE_HAS_ORT=1)
    set_target_properties(sandbox_app PROPERTIES BUILD_RPATH "${ONNXRUNTIME_DIR}/lib")
  endif()
  target_compile_options(sandbox_app PRIVATE ${CRUCIBLE_CXX_WARNINGS} -Wno-missing-field-initializers)
endif()
