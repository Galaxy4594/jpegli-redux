// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <string>
#include <vector>

#include "lib/base/common.h"
#include "lib/base/printf_macros.h"
#include "lib/base/span.h"
#include "lib/extras/dec/decode.h"
#include "lib/extras/enc/jpegli.h"
#include "lib/extras/packed_image.h"
#include "lib/extras/time.h"
#include "lib/jpegli/encode.h"
#include "tools/args.h"
#include "tools/cmdline.h"
#include "tools/file_io.h"
#include "tools/speed_stats.h"

namespace jpegli_tools {
namespace {

struct Args {
  void AddCommandLineOptions(CommandLineParser* cmdline) {
    std::string input_help("the input can be ");
    input_help.append(jpegli::extras::ListOfDecodeCodecs());
    cmdline->AddPositionalOption("INPUT", /* required = */ true, input_help,
                                 &file_in);
    cmdline->AddPositionalOption("OUTPUT", /* required = */ true,
                                 "the compressed JPEG output file", &file_out);

    cmdline->AddOptionFlag('\0', "disable_output",
                           "No output file will be written (for benchmarking)",
                           &disable_output, &SetBooleanTrue, 1);

    cmdline->AddOptionValue(
        'x', "dec-hints", "key=value",
        "color_space indicates the ColorEncoding, see Description();\n"
        "    icc_pathname refers to a binary file containing an ICC profile.",
        &color_hints_proxy, &ParseAndAppendKeyValue<ColorHintsProxy>, 1);

    opt_distance_id = cmdline->AddOptionValue(
        'd', "distance", "maxError",
        "Max. butteraugli distance, lower = higher quality.\n"
        "    1.0 = visually lossless (default).\n"
        "    Recommended range: 0.5 .. 3.0. Allowed range: 0.0 ... 25.0.\n"
        "    Mutually exclusive with --quality and --target_size.",
        &settings.distance, &ParseFloat);

    opt_quality_id = cmdline->AddOptionValue(
        'q', "quality", "QUALITY",
        "Quality setting (is remapped to --distance)."
        "    Default is quality 90.\n"
        "    Quality values roughly match libjpeg quality.\n"
        "    Recommended range: 68 .. 96. Allowed range: 1 .. 100.\n"
        "    Mutually exclusive with --distance and --target_size.",
        &quality, &ParseSigned);

    cmdline->AddOptionValue('\0', "chroma_subsampling", "444|440|422|420",
                            "Chroma subsampling setting.",
                            &settings.chroma_subsampling, &ParseString);

    opt_progressive_id = cmdline->AddOptionValue(
        'p', "progressive_level", "N",
        "Progressive level setting. Range: 0 .. 3.\n"
        "    Default: 2. 0=sequential, 3=per-component optimal scan search.",
        &settings.progressive_level, &ParseSigned);

    cmdline->AddOptionFlag('\0', "xyb", "Convert to XYB colorspace",
                           &settings.xyb, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag('\0', "rgb",
                           "Compress in RGB colorspace (very inefficient)",
                           &settings.rgb, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag(
        '\0', "yuv",
        "Compress in YCbCr colorspace (disables auto RGB at quality 100 / distance 0)",
        &settings.yuv, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag('\0', "sharp_yuv",
                           "Use true linear-light sharp YUV downsampling for 4:2:0",
                           &settings.use_sharpyuv, &SetBooleanTrue, 1);

    cmdline->AddOptionValue(
        '\0', "aq_mode", "0|1|2|3",
        "Adaptive quantization mode: 0=off, 1=old behavior, 2=fast consolidated AQ+wd-quant (default: 2), 3=AQ2+trellis_rdoq+p3.",
        &settings.adaptive_quantization_mode, &ParseSigned, 1);

    cmdline->AddOptionValue(
        '\0', "aq_scale", "FLOAT",
        "Adaptive quantization scale factor. (If omitted or negative, auto).",
        &settings.aq_scale, &ParseFloat, 1);

    cmdline->AddOptionFlag(
        '\0', "visual_energy_correction",
        "Enable visual energy correction (AQ mode 2)",
        &enable_visual_energy_correction, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag(
        '\0', "novisual_energy_correction",
        "Disable visual energy correction (use AQ mode 1)",
        &disable_visual_energy_correction, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag(
        '\0', "energy_based_rdoq",
        "Enable energy-based RDOQ (AC energy protection and trellis-lite deadzoning, enabled by default in AQ mode 2)",
        &enable_energy_based_rdoq, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag(
        '\0', "noenergy_based_rdoq",
        "Disable energy-based RDOQ",
        &disable_energy_based_rdoq, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag(
        '\0', "correct_aq",
        "Alias for --energy_based_rdoq",
        &enable_energy_based_rdoq, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag(
        '\0', "nocorrect_aq",
        "Alias for --noenergy_based_rdoq",
        &disable_energy_based_rdoq, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag(
        '\0', "wasserstein_quant",
        "Enable Wasserstein optimal transport quantization and energy conservation.",
        &settings.wasserstein_quant, &SetBooleanTrue, 1);

    opt_nowd_id = cmdline->AddOptionFlag(
        '\0', "nowasserstein_quant",
        "Disable Wasserstein optimal transport quantization.",
        &settings.wasserstein_quant, &SetBooleanFalse, 1);

    cmdline->AddOptionFlag(
        '\0', "trellis_rdoq",
        "Enable sparse-bitmask Viterbi trellis RDOQ using real Huffman AC bit lengths.",
        &settings.trellis_rdoq, &SetBooleanTrue, 1);

    opt_notrellis_id = cmdline->AddOptionFlag(
        '\0', "notrellis_rdoq",
        "Disable Viterbi trellis RDOQ.",
        &settings.trellis_rdoq, &SetBooleanFalse, 1);

    cmdline->AddOptionValue(
        '\0', "trellis_lambda", "FLOAT",
        "Rate-distortion lambda for --trellis_rdoq (default: auto).",
        &settings.trellis_lambda, &ParseFloat, 1);

    cmdline->AddOptionFlag(
        '\0', "spatial_refine",
        "Enable AQ3 spatial text/gradient/edge refinement (default: on in AQ3).",
        &settings.spatial_refine, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag(
        '\0', "nospatial_refine",
        "Disable AQ3 spatial refinement passes (faster AQ3).",
        &settings.spatial_refine, &SetBooleanFalse, 1);

    cmdline->AddOptionFlag(
        '\0', "std_quant",
        "Use quantization tables based on Annex K of the JPEG standard.",
        &settings.use_std_quant_tables, &SetBooleanTrue, 1);

    cmdline->AddOptionFlag(
        '\0', "noadaptive_quantization", "Disable adaptive quantization.",
        &settings.use_adaptive_quantization, &SetBooleanFalse, 1);

    cmdline->AddOptionFlag(
        '\0', "fixed_code",
        "Disable Huffman code optimization. Must be used together with -p 0.",
        &settings.optimize_coding, &SetBooleanFalse, 1);

    cmdline->AddOptionValue(
        '\0', "target_size", "N",
        "If non-zero, set target size in bytes. This is useful for image \n"
        "    quality comparisons, but makes encoding speed up to 20x slower.\n"
        "    Mutually exclusive with --distance and --quality.",
        &settings.target_size, &ParseUnsigned, 2);

    cmdline->AddOptionValue('\0', "num_reps", "N",
                            "How many times to compress. (For benchmarking).",
                            &num_reps, &ParseUnsigned, 1);

    cmdline->AddOptionFlag('\0', "quiet", "Suppress informative output", &quiet,
                           &SetBooleanTrue, 1);

    cmdline->AddOptionValue(
        '\0', "color_shift_correction", "FLOAT",
        "Color shift correction factor (0.0 to 1.0) to align Cb quantization\n"
        "    and deadzoning with Cr. If negative or omitted, auto-detected.",
        &color_shift_correction, &ParseFloat, 1);

    cmdline->AddOptionFlag(
        'v', "verbose",
        "Verbose output; can be repeated, also applies to help (!).", &verbose,
        &SetBooleanTrue);
  }

  const char* file_in = nullptr;
  const char* file_out = nullptr;
  bool disable_output = false;
  ColorHintsProxy color_hints_proxy;
  jpegli::extras::JpegSettings settings;
  int quality = 90;
  size_t num_reps = 1;
  bool quiet = false;
  bool verbose = false;
  bool enable_visual_energy_correction = false;
  bool disable_visual_energy_correction = false;
  bool enable_energy_based_rdoq = false;
  bool disable_energy_based_rdoq = false;
  float color_shift_correction = -1.0f;
  // References (ids) of specific options to check if they were matched.
  CommandLineParser::OptionId opt_distance_id = -1;
  CommandLineParser::OptionId opt_quality_id = -1;
  CommandLineParser::OptionId opt_progressive_id = -1;
  CommandLineParser::OptionId opt_nowd_id = -1;
  CommandLineParser::OptionId opt_notrellis_id = -1;
};

bool ValidateArgs(const Args& args) {
  const jpegli::extras::JpegSettings& settings = args.settings;
  if (settings.distance < 0.0 || settings.distance > 25.0) {
    fprintf(stderr, "Invalid --distance argument\n");
    return false;
  }
  if (args.quality <= 0 || args.quality > 100) {
    fprintf(stderr, "Invalid --quality argument\n");
    return false;
  }
  if ((settings.rgb ? 1 : 0) + (settings.xyb ? 1 : 0) +
          (settings.yuv ? 1 : 0) >
      1) {
    fprintf(stderr, "Cannot specify more than one of --rgb, --xyb, and --yuv\n");
    return false;
  }
  std::string cs = settings.chroma_subsampling;
  if (!cs.empty() && cs != "444" && cs != "440" && cs != "422" && cs != "420") {
    fprintf(stderr, "Invalid --chroma_subsampling argument\n");
    return false;
  }
  if (settings.rgb && !cs.empty() && cs != "444") {
    fprintf(stderr, "RGB colorspace only supports 4:4:4 (no subsampling)\n");
    return false;
  }
  if (settings.progressive_level < 0 || settings.progressive_level > 3) {
    fprintf(stderr, "Invalid --progressive_level argument\n");
    return false;
  }
  if (settings.progressive_level > 0 && !settings.optimize_coding) {
    fprintf(stderr, "--fixed_code must be used together with -p 0\n");
    return false;
  }
  return true;
}

bool SetDistance(const Args& args, const CommandLineParser& cmdline,
                 jpegli::extras::JpegSettings* settings) {
  bool distance_set = cmdline.GetOption(args.opt_distance_id)->matched();
  bool quality_set = cmdline.GetOption(args.opt_quality_id)->matched();
  int num_quality_settings = (distance_set ? 1 : 0) + (quality_set ? 1 : 0) +
                             (args.settings.target_size > 0 ? 1 : 0);
  if (num_quality_settings > 1) {
    fprintf(
        stderr,
        "Only one of --distance, --quality, or --target_size can be set.\n");
    return false;
  }
  if (quality_set) {
    settings->quality = args.quality;
  }
  return true;
}

int CJpegliMain(int argc, const char* argv[]) {
  Args args;
  CommandLineParser cmdline;
  args.AddCommandLineOptions(&cmdline);

  if (!cmdline.Parse(argc, const_cast<const char**>(argv))) {
    // Parse already printed the actual error cause.
    fprintf(stderr, "Use '%s -h' for more information.\n", argv[0]);
    return EXIT_FAILURE;
  }

  if (cmdline.HelpFlagPassed() || !args.file_in) {
    cmdline.PrintHelp();
    return EXIT_SUCCESS;
  }

  if (!args.file_out && !args.disable_output) {
    fprintf(stderr,
            "No output file specified and --disable_output flag not passed.\n");
    return EXIT_FAILURE;
  }

  if (args.disable_output && !args.quiet) {
    fprintf(stderr,
            "Encoding will be performed, but the result will be discarded.\n");
  }

  std::vector<uint8_t> input_bytes;
  if (!ReadFile(args.file_in, &input_bytes)) {
    fprintf(stderr, "Failed to read input image %s\n", args.file_in);
    return EXIT_FAILURE;
  }

  jpegli::extras::PackedPixelFile ppf;
  if (!jpegli::extras::DecodeBytes(jpegli::Bytes(input_bytes),
                                   args.color_hints_proxy.target, &ppf)) {
    fprintf(stderr, "Failed to decode input image %s\n", args.file_in);
    return EXIT_FAILURE;
  }

  if (!args.quiet) {
    fprintf(stderr, "Read %ux%u image, %" PRIuS " bytes.\n", ppf.info.xsize,
            ppf.info.ysize, input_bytes.size());
  }
  // Release raw encoded input bytes before pre-scans and JPEG encoding to cut
  // peak memory usage (especially significant for large uncompressed PPMs).
  std::vector<uint8_t>().swap(input_bytes);

  // Determine effective distance/subsampling/colorspace before pre-scans.
  float calculated_distance =
      cmdline.GetOption(args.opt_quality_id)->matched()
          ? jpegli_quality_to_distance(args.settings.quality)
          : args.settings.distance;

  bool chroma_subsampling_specified =
      !args.settings.chroma_subsampling.empty();
  std::string effective_subsampling;
  bool heuristic_420_applied = false;
  bool heuristic_rgb_applied = false;

  if (args.settings.rgb) {
    effective_subsampling = "444";
  } else if (chroma_subsampling_specified) {
    effective_subsampling = args.settings.chroma_subsampling;
  } else if (!args.settings.xyb && calculated_distance >= 1.9f) {
    effective_subsampling = "420";
    heuristic_420_applied = true;
  } else {
    effective_subsampling = "444";
  }

  if (!args.settings.rgb && !args.settings.xyb && !args.settings.yuv &&
      calculated_distance <= 0.01f && ppf.info.num_color_channels >= 3) {
    heuristic_rgb_applied = true;
  }

  bool is_420 = !args.settings.rgb && (effective_subsampling == "420");

  {
    float correction = args.color_shift_correction;
    if (correction < 0.0f) {
      if (args.settings.xyb || args.settings.rgb || heuristic_rgb_applied) {
        correction = 0.0f;
      } else {
        const bool is_explicit_444 = (effective_subsampling == "444");
        correction = jpegli::extras::DetectColorShiftCorrection(
            ppf, is_explicit_444, args.settings.use_sharpyuv);
      }
    } else {
      correction = std::min(1.0f, std::max(0.0f, correction));
      if (correction >= 0.95f) {
        correction = 1.0f;
      }
    }
    args.settings.color_shift_correction = correction;
    if (!args.quiet && correction > 0.0f) {
      fprintf(stderr, "Color shift correction factor: %.3f\n", correction);
    }
    // Auto-detect saturated red/cyan/magenta content once up front so
    // --target_size iterations reuse the result without re-scanning.
    if (!args.settings.xyb && !args.settings.rgb && !heuristic_rgb_applied &&
        !args.settings.use_std_quant_tables) {
      float sat_scale = jpegli::extras::DetectSaturatedRedChromaScale(ppf);
      args.settings.chroma_ac_scale = sat_scale;
      if (!args.quiet && sat_scale != 1.0f) {
        fprintf(stderr, "Saturated chroma AC scale: %.2f\n", sat_scale);
      }
    }
  }

  if (!ValidateArgs(args) || !SetDistance(args, cmdline, &args.settings)) {
    return EXIT_FAILURE;
  }

  if (!args.settings.use_adaptive_quantization) {
    args.settings.adaptive_quantization_mode = 0;
  } else if (args.settings.adaptive_quantization_mode == 0) {
    args.settings.use_adaptive_quantization = false;
  }

  if (args.enable_visual_energy_correction) {
    args.settings.visual_energy_correction = true;
  } else if (args.disable_visual_energy_correction) {
    args.settings.visual_energy_correction = false;
  } else if (args.settings.adaptive_quantization_mode <= 1) {
    args.settings.visual_energy_correction = false;
  } else {
    args.settings.visual_energy_correction = true;
  }

  if (args.enable_energy_based_rdoq) {
    args.settings.energy_based_rdoq = 1;
  } else if (args.disable_energy_based_rdoq) {
    args.settings.energy_based_rdoq = 0;
  } else if (args.settings.adaptive_quantization_mode <= 1) {
    args.settings.energy_based_rdoq = 0;
  } else {
    args.settings.energy_based_rdoq = 1;
  }

  if (args.settings.adaptive_quantization_mode >= 2) {
    if (!cmdline.GetOption(args.opt_nowd_id)->matched()) {
      args.settings.wasserstein_quant = true;
    }
  }
  if (args.settings.adaptive_quantization_mode >= 3) {
    if (!cmdline.GetOption(args.opt_notrellis_id)->matched()) {
      args.settings.trellis_rdoq = true;
    }
    if (!cmdline.GetOption(args.opt_progressive_id)->matched()) {
      args.settings.progressive_level = 3;
    }
  }
  if (!args.quiet) {
    if (heuristic_420_applied) {
      if (!args.settings.use_sharpyuv && !args.settings.xyb) {
        fprintf(stderr,
                "At lower qualities 4:2:0 subsampling is active, consider "
                "trying --sharp_yuv for sharper chroma downsampling.\n");
      } else {
        fprintf(stderr, "At lower qualities 4:2:0 subsampling is active.\n");
      }
    } else if (is_420 && !args.settings.use_sharpyuv && !args.settings.xyb) {
      fprintf(stderr,
              "Consider trying --sharp_yuv for sharper chroma downsampling.\n");
    }
    if (heuristic_rgb_applied) {
      fprintf(stderr, "At quality 100 switching to RGB colorspace.\n");
    }

    if (args.verbose) {
      float effective_aq_scale = args.settings.aq_scale;
      bool aq_scale_auto = false;
      if (effective_aq_scale < 0.0f) {
        effective_aq_scale =
            std::min(1.0f, std::max(0.0f, calculated_distance * 0.5f));
        aq_scale_auto = true;
      }
      fprintf(stderr, "Verbose encoding parameters:\n");
      if (args.settings.use_adaptive_quantization &&
          args.settings.adaptive_quantization_mode > 0) {
        fprintf(stderr, "  AQ mode: %d (%s)\n",
                args.settings.adaptive_quantization_mode,
                args.settings.adaptive_quantization_mode == 2
                    ? "spatial AQ + visual energy correction"
                    : "legacy AQ");
        fprintf(stderr, "  AQ scale: %.3f (%s)\n", effective_aq_scale,
                aq_scale_auto ? "auto-computed from distance" : "manual");
        fprintf(stderr, "  Visual energy correction: %s\n",
                args.settings.visual_energy_correction ? "enabled"
                                                       : "disabled");
        fprintf(stderr, "  Energy-based RDOQ: %s\n",
                args.settings.energy_based_rdoq == 1 ? "enabled"
                                                     : "disabled");
      } else {
        fprintf(stderr, "  Adaptive quantization: disabled\n");
      }
      fprintf(stderr, "  Color shift correction factor: %.3f (%s)\n",
              args.settings.color_shift_correction,
              args.color_shift_correction < 0.0f ? "auto-detected"
                                                 : "manual");
      fprintf(stderr, "  Wasserstein quant: %s\n",
              args.settings.wasserstein_quant ? "enabled" : "disabled");
      fprintf(stderr, "  Sharp YUV downsampling: %s\n",
              args.settings.use_sharpyuv ? "enabled" : "disabled");
    }

    const jpegli::extras::JpegSettings& s = args.settings;
    const char* colorspace_str =
        s.xyb ? "XYB" : (s.rgb || heuristic_rgb_applied ? "RGB" : "YUV");
    const char* aq_str = "noAQ";
    if (s.use_adaptive_quantization && s.adaptive_quantization_mode > 0) {
      aq_str = s.adaptive_quantization_mode >= 3
                   ? "AQ3"
                   : (s.adaptive_quantization_mode == 2 ? "AQ2" : "AQ1");
    }
    fprintf(stderr, "Encoding [%s%s d%.3f%s%s %s p%d %s]\n",
            colorspace_str, effective_subsampling.c_str(),
            calculated_distance, s.use_std_quant_tables ? " StdQuant" : "",
            s.use_sharpyuv ? " SharpYUV" : "",
            aq_str, s.progressive_level,
            s.optimize_coding ? "OPT" : "FIX");
  }

  jpegli_tools::SpeedStats stats;
  std::vector<uint8_t> jpeg_bytes;
  for (size_t num_rep = 0; num_rep < args.num_reps; ++num_rep) {
    const double t0 = jpegli::Now();
    if (!jpegli::extras::EncodeJpeg(ppf, args.settings, nullptr, &jpeg_bytes)) {
      fprintf(stderr, "jpegli encoding failed\n");
      return EXIT_FAILURE;
    }
    const double t1 = jpegli::Now();
    stats.NotifyElapsed(t1 - t0);
    stats.SetImageSize(ppf.info.xsize, ppf.info.ysize);
  }

  if (args.file_out && !args.disable_output) {
    if (!WriteFile(args.file_out, jpeg_bytes)) {
      fprintf(stderr, "Could not write jpeg to %s\n", args.file_out);
      return EXIT_FAILURE;
    }
  }
  if (!args.quiet) {
    fprintf(stderr, "Compressed to %" PRIuS " bytes ", jpeg_bytes.size());
    const double num_pixels =
        static_cast<double>(ppf.info.xsize) * ppf.info.ysize;
    const double bpp =
        static_cast<double>(jpeg_bytes.size() * jpegli::kBitsPerByte) /
        num_pixels;
    fprintf(stderr, "(%.3f bpp).\n", bpp);
    stats.Print(1);
  }
  return EXIT_SUCCESS;
}

}  // namespace
}  // namespace jpegli_tools

int main(int argc, const char** argv) {
  return jpegli_tools::CJpegliMain(argc, argv);
}
