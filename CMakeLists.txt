cmake_minimum_required(VERSION 2.8.12)
project(msckf_vio)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-std=c++14)
add_definitions(-DTHESIS_LOG)

# Modify cmake module path if new .cmake files are required
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_CURRENT_LIST_DIR}/cmake")

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  tf
  nav_msgs
  sensor_msgs
  geometry_msgs
  eigen_conversions
  tf_conversions
  random_numbers
  message_generation
  nodelet
  image_transport
  cv_bridge
  message_filters
  pcl_conversions
  pcl_ros
  std_srvs
)

## System dependencies are found with CMake's conventions
find_package(Boost REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(SuiteSparse REQUIRED)
find_package(Ceres REQUIRED)

##################
## ROS messages ##
##################
add_message_files(
  FILES

  FeatureMeasurement.msg
  CameraMeasurement.msg
  TrackingInfo.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
)

###################################
## catkin specific configuration ##
###################################
catkin_package(
  INCLUDE_DIRS include
  LIBRARIES msckf_vio image_processor
  CATKIN_DEPENDS
    roscpp std_msgs tf nav_msgs sensor_msgs geometry_msgs
    eigen_conversions tf_conversions random_numbers message_runtime
    image_transport cv_bridge message_filters pcl_conversions
    pcl_ros std_srvs
  DEPENDS Boost EIGEN3 OpenCV SUITESPARSE
)

###########
## Build ##
###########

include_directories(
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/include/loop_closure  # [新增] 方便引用 ThirdParty
  ${catkin_INCLUDE_DIRS}/src
  ${EIGEN3_INCLUDE_DIR}
  ${Boost_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${SUITESPARSE_INCLUDE_DIRS}
  ${CERES_INCLUDE_DIRS}
)

# Msckf Vio
# add sfm initializtion file
add_library(msckf_vio
  src/msckf_vio.cpp
  src/initial_sfm.cpp
  src/utils.cpp
)
add_dependencies(msckf_vio
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

# add opencv lib for sfm init. file
target_link_libraries(msckf_vio
  ${catkin_LIBRARIES}
  ${SUITESPARSE_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# ================= LOOP CLOSURE MODULE START =================

# 添加开关，默认开启
option(USE_LOOP_CLOSURE "Enable Loop Closure Module" ON)

if(USE_LOOP_CLOSURE)
  message(STATUS "Loop Closure Module is ENABLED")
  
  # 编译 ThirdParty 库 (DBoW2, DVision, DUtils)
  add_library(vins_thirdparty STATIC
    src/ThirdParty/DBoW/BowVector.cpp
    src/ThirdParty/DBoW/FBrief.cpp
    src/ThirdParty/DBoW/FeatureVector.cpp
    src/ThirdParty/DBoW/QueryResults.cpp
    src/ThirdParty/DBoW/ScoringObject.cpp
    src/ThirdParty/DUtils/Random.cpp
    src/ThirdParty/DUtils/Timestamp.cpp
    src/ThirdParty/DVision/BRIEF.cpp
    src/ThirdParty/VocabularyBinary.cpp
  )
  # 强制为这个静态库生成位置无关代码 (PIC)
  set_target_properties(vins_thirdparty PROPERTIES POSITION_INDEPENDENT_CODE ON)

  # ThirdParty 依赖 OpenCV
  target_link_libraries(vins_thirdparty ${OpenCV_LIBRARIES})

  # 将 loop_closure.cpp 加入到主库 msckf_vio 中
  target_sources(msckf_vio PRIVATE src/loop_closure.cpp)

  # 强制告诉 msckf_vio 去 src 文件夹下找头文件
  target_include_directories(msckf_vio PUBLIC ${PROJECT_SOURCE_DIR}/src)
  
  # 将 msckf_vio 链接到 ThirdParty 库和 Ceres 库
  target_link_libraries(msckf_vio vins_thirdparty ${CERES_LIBRARIES})

  # 传递宏定义给 C++ 代码，用于 #if LOOP_CLOSURE 判断
  target_compile_definitions(msckf_vio PRIVATE LOOP_CLOSURE=1)

  # --- [Step 1 验证用] 临时测试可执行文件 ---
  # 验证 ThirdParty 是否编译成功，Step 1 完成后可注释掉
  add_executable(test_dbow src/test_dbow.cpp)
  target_link_libraries(test_dbow vins_thirdparty ${catkin_LIBRARIES})

else()
  message(STATUS "Loop Closure Module is DISABLED")
  target_compile_definitions(msckf_vio PRIVATE LOOP_CLOSURE=0)
endif()

# ================= LOOP CLOSURE MODULE END =================

# Msckf Vio nodelet
add_library(msckf_vio_nodelet
  src/msckf_vio_nodelet.cpp
)
add_dependencies(msckf_vio_nodelet
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)
target_link_libraries(msckf_vio_nodelet
  msckf_vio
  ${catkin_LIBRARIES}
)

# Image processor
add_library(image_processor
  src/image_processor.cpp
  src/utils.cpp
)
add_dependencies(image_processor
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)
target_link_libraries(image_processor
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

# Image processor nodelet
add_library(image_processor_nodelet
  src/image_processor_nodelet.cpp
)
add_dependencies(image_processor_nodelet
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)
target_link_libraries(image_processor_nodelet
  image_processor
  ${catkin_LIBRARIES}
)

#############
## Install ##
#############

install(TARGETS
  msckf_vio msckf_vio_nodelet image_processor image_processor_nodelet
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
  PATTERN "*_nodelet.h" EXCLUDE
)

install(FILES nodelets.xml
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

#############
## Testing ##
#############

if(CATKIN_ENABLE_TESTING)
  # Feature initialization test
  catkin_add_gtest(test_feature_init
    test/feature_initialization_test.cpp
  )
  add_dependencies(test_feature_init
    ${${PROJECT_NAME}_EXPORTED_TARGETS}
    ${catkin_EXPORTED_TARGETS}
  )
  target_link_libraries(test_feature_init
    ${catkin_LIBRARIES}
  )

  # Math utils test
  catkin_add_gtest(test_math_utils
    test/math_utils_test.cpp
  )
endif()
