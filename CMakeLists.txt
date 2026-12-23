cmake_minimum_required(VERSION 3.16)
project(coarm7_isaac_lab)
find_package(ament_cmake REQUIRED)
install(DIRECTORY assets scripts ros2 robots examples tasks agents DESTINATION share/${PROJECT_NAME}
        PATTERN "__pycache__" EXCLUDE)
ament_package()
