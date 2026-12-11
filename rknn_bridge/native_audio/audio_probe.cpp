#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <stdexcept>
#include <string>

namespace {

constexpr std::uint64_t file_limit = 16 * 1024 * 1024;
constexpr unsigned frames_per_second = 50;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void read_exact(std::istream& input, unsigned char* bytes, std::size_t count) {
    require(bool(input.read(reinterpret_cast<char*>(bytes), static_cast<std::streamsize>(count))),
            "Truncated or unreadable WAV file");
}

unsigned u16(const unsigned char* p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 8);
}

std::uint32_t u32(const unsigned char* p) {
    return u16(p) | (std::uint32_t(u16(p + 2)) << 16);
}

bool fourcc(const unsigned char* bytes, const char* code) {
    return std::equal(bytes, bytes + 4, code);
}

struct AudioData {
    unsigned rate = 0;
    std::uint64_t offset = 0;
    std::uint32_t size = 0;
};

AudioData read_header(std::ifstream& input, std::uint64_t size) {
    std::array<unsigned char, 16> bytes{};
    read_exact(input, bytes.data(), 12);
    require(fourcc(bytes.data(), "RIFF") && fourcc(bytes.data() + 8, "WAVE"), "Expected RIFF/WAVE");
    require(std::uint64_t(u32(bytes.data() + 4)) + 8 == size, "RIFF size does not match the file");
    AudioData data;
    for (std::uint64_t pos = 12; pos < size;) {
        require(size - pos >= 8, "Incomplete WAV chunk header");
        input.seekg(static_cast<std::streamoff>(pos));
        read_exact(input, bytes.data(), 8);
        const auto length = u32(bytes.data() + 4);
        pos += 8;
        const std::uint64_t padded = std::uint64_t(length) + (length % 2);
        require(padded <= size - pos, "WAV chunk exceeds RIFF bounds");
        if (fourcc(bytes.data(), "fmt ")) {
            require(data.rate == 0 && length >= 16, "Invalid or repeated WAV fmt chunk");
            read_exact(input, bytes.data(), 16);
            require(u16(bytes.data()) == 1 && u16(bytes.data() + 2) == 1 &&
                    u16(bytes.data() + 14) == 16, "Expected mono 16-bit integer PCM WAV");
            data.rate = u32(bytes.data() + 4);
            require(data.rate >= 8000 && data.rate <= 192000, "Sample rate must be 8000..192000 Hz");
            require(u16(bytes.data() + 12) == 2 && u32(bytes.data() + 8) == 2 * data.rate,
                    "Invalid PCM block alignment or byte rate");
        } else if (fourcc(bytes.data(), "data")) {
            require(data.offset == 0 && length > 0 && length % 2 == 0, "Invalid or repeated WAV data chunk");
            data.offset = pos;
            data.size = length;
        }
        pos += padded;
    }
    require(data.rate != 0 && data.offset != 0, "Missing WAV fmt or data chunk");
    return data;
}

double dbfs(double amplitude) {
    return 20 * std::log10(std::max(1e-6, amplitude));
}

void analyze(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    require(input.is_open(), "Cannot open WAV input");
    const auto file_size = input.tellg();
    require(file_size >= 12 && file_size <= static_cast<std::streamoff>(file_limit),
            "Expected WAV file size between 12 bytes and 16 MiB");
    input.seekg(0);
    const AudioData data = read_header(input, static_cast<std::uint64_t>(file_size));
    input.seekg(static_cast<std::streamoff>(data.offset));

    const std::uint32_t samples = data.size / 2;
    std::array<unsigned char, 8192> buffer{};
    double sum = 0, energy = 0, peak = 0, frame_energy = 0;
    unsigned clipped = 0, frames = 0, active = 0, frame_samples = 0;
    std::uint32_t clip_start = 0, clip_end = 0;
    // Round boundaries from elapsed sample time so e.g. 11025 Hz never drifts.
    const auto frame_end = [&](unsigned frame) {
        return (std::uint64_t(frame) * data.rate + frames_per_second - 1) / frames_per_second;
    };
    auto boundary = frame_end(1);
    for (std::uint32_t first = 0; first < samples;) {
        const auto count = std::min<std::uint32_t>(samples - first, buffer.size() / 2);
        read_exact(input, buffer.data(), count * 2);
        for (std::uint32_t i = 0; i < count; ++i) {
            const int bits = static_cast<int>(u16(buffer.data() + 2 * i));
            const int pcm = bits < 32768 ? bits : bits - 65536;
            const double value = pcm / 32768.0;
            sum += value;
            energy += value * value;
            peak = std::max(peak, std::abs(value));
            if (pcm == -32768 || pcm == 32767) {
                if (clipped == 0) {
                    clip_start = first + i;
                }
                // This is the end of the last full-scale sample. Gaps may occur.
                clip_end = first + i + 1;
                ++clipped;
            }
            frame_energy += value * value;
            ++frame_samples;
            const auto consumed = first + i + 1;
            if (consumed == boundary || consumed == samples) {
                active += frame_energy >= 0.0001 * frame_samples;
                ++frames;
                frame_samples = 0;
                frame_energy = 0;
                boundary = frame_end(frames + 1);
            }
        }
        first += count;
    }
    std::cout.imbue(std::locale::classic());
    std::cout << std::setprecision(12) << "{\"sample_rate_hz\":" << data.rate
              << ",\"channels\":1,\"sample_count\":" << samples
              << ",\"duration_ms\":" << 1000.0 * samples / data.rate
              << ",\"rms_dbfs\":" << dbfs(std::sqrt(energy / samples))
              << ",\"peak_dbfs\":" << dbfs(peak)
              << ",\"dc_offset\":" << sum / samples
              << ",\"clipped_fraction\":" << double(clipped) / samples;
    if (clipped) {
        std::cout << ",\"clip_start_ms\":" << 1000.0 * clip_start / data.rate
                  << ",\"clip_end_ms\":" << 1000.0 * clip_end / data.rate;
    } else {
        std::cout << ",\"clip_start_ms\":null,\"clip_end_ms\":null";
    }
    std::cout << ",\"frame_count\":" << frames
              << ",\"active_frame_fraction\":" << double(active) / frames << "}\n";
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    if (argc != 2) {
        std::cerr << "Usage: rknn-audio-probe <mono-pcm16.wav>\n";
        return 2;
    }
    try {
        analyze(argv[1]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
