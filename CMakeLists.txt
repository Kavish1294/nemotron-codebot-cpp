cmake_minimum_required(VERSION 3.16)
project(codebot CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CURL REQUIRED)

include(FetchContent)
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(json)

add_executable(codebot src/main.cpp src/llm.cpp src/tools.cpp)
target_link_libraries(codebot PRIVATE CURL::libcurl nlohmann_json::nlohmann_json)
target_compile_options(codebot PRIVATE -Wall -Wextra)
