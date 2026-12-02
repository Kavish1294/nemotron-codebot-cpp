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
FetchContent_Declare(httplib
  URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.18.1.tar.gz
  URL_HASH SHA256=405abd8170f2a446fc8612ac635d0db5947c0d2e156e32603403a4496255ff00
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(json httplib)

# Shared by the terminal client and the REST API.
add_library(codebot_core STATIC src/agent.cpp src/llm.cpp src/tools.cpp)
target_include_directories(codebot_core PUBLIC src)
target_link_libraries(codebot_core PUBLIC CURL::libcurl nlohmann_json::nlohmann_json)
target_compile_options(codebot_core PRIVATE -Wall -Wextra)

add_executable(codebot src/main.cpp)
target_link_libraries(codebot PRIVATE codebot_core)
target_compile_options(codebot PRIVATE -Wall -Wextra)

find_package(Threads REQUIRED)
# Embed the web UI in the API binary so it can run from any directory.
file(READ ${CMAKE_SOURCE_DIR}/web/index.html WEB_UI_HTML)
configure_file(src/web_ui.hpp.in ${CMAKE_BINARY_DIR}/generated/web_ui.hpp @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS web/index.html)

add_executable(codebot-api src/api_main.cpp)
target_include_directories(codebot-api PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(codebot-api PRIVATE codebot_core httplib::httplib Threads::Threads)
target_compile_options(codebot-api PRIVATE -Wall -Wextra)

add_executable(codebot-bench src/bench_main.cpp)
target_link_libraries(codebot-bench PRIVATE codebot_core)
target_compile_options(codebot-bench PRIVATE -Wall -Wextra)
