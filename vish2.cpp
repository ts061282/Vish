// vish2.cpp — Video contact-sheet generator with a GPU-accelerated build phase.
//
// Pipeline overview:
//   - probeVideo / parseSettings / resolveVrMode  — open source, load config
//   - computeGeometry (static or display-fit dynamic mode) — grid + output dims
//   - runBuildPhaseGpu (NVDEC + double-buffered cv::cuda::Stream) when CUDA is
//     available; runBuildPhaseCpu (decoder thread + ring buffer) otherwise
//   - runWritePhase — parallel cv::freetype timestamping + sequential encode
//     (NVENC when available, cv::VideoWriter otherwise)
//
// Build: see .vscode/tasks.json. Static OpenCV world build + vcpkg static-md
// dependencies, dynamic CUDA toolkit DLLs, FreeType from opencv_contrib.

#include <opencv2/opencv.hpp>
#include <opencv2/cudawarping.hpp>   // cv::cuda::resize
#include <opencv2/cudaarithm.hpp>    // cv::cuda::GpuMat, Stream, HostMem
#include <opencv2/cudacodec.hpp>     // cv::cudacodec::VideoReader (NVDEC)
#include <opencv2/freetype.hpp>      // cv::freetype::Freetype
#include <iostream>
#include <fstream>
#include <chrono>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstdio>
#include <cmath>
#include <cctype>
#include <limits>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <memory>
#include <deque>
#define NOMINMAX
#include <Windows.h>

// =====================================================================
// Configuration and runtime data
// =====================================================================

struct Config {
	int gridCols = 10;
	int gridRows = 10;
	bool dynamicBuild = true;    // true: size output to display via targetDuration
	int targetDuration = 0;       // target output duration (seconds), used when dynamicBuild

	int fourccOverride = 0;
	bool detectSourceCodec = true;   // use source video's fourcc; codec_code is fallback
	std::string extension = "mp4";
	bool verboseName = false;

	bool timestamps = true;
	bool timestampBox = true;
	cv::Scalar fontColor = cv::Scalar(255, 255, 255);
	cv::Scalar boxColor  = cv::Scalar(0, 0, 0);
	float fontScaleHeight = 108.0f;
	std::string fontPath = "C:/Windows/Fonts/consola.ttf";

	bool timeVertical = false;
	bool translate = false;

	// VR layout. Forced fields hold the user-specified override from XML;
	// when autoVrDetect is true, filename tokens (_LR, _SBS, _OU, _TB, ...)
	// take precedence and overwrite the runtime fields below. The runtime
	// fields are what Compositor / GpuCompositor / computeGeometry consult.
	bool autoVrDetect = false;
	bool vrSideBySideForced = false;
	bool vrUpDownForced = false;
	bool vrSideBySide = false;
	bool vrUpDown = false;
};

struct VideoInfo {
	double fps = 0.0;
	int frameCount = 0;
	int width = 0;
	int height = 0;
	int fourcc = 0;
};

struct GridGeometry {
	int cols = 0, rows = 0;
	int cells = 0;
	int framesPerCell = 0;
	int cellWidth = 0, cellHeight = 0;
	int outWidth = 0, outHeight = 0;
	cv::Point fontPos;
	cv::Point vrFontPos;
};

// =====================================================================
// XML settings parsing (cv::FileStorage)
// =====================================================================
//
// Expected XML form (cv::FileStorage syntax — strings and booleans must be
// wrapped in literal double quotes; numbers are bare):
//   <?xml version="1.0"?>
//   <opencv_storage>
//     <grid_width>10</grid_width>
//     <grid_height>10</grid_height>
//     <dynamic_build>"True"</dynamic_build>
//     <target_duration>15</target_duration>
//     <res_width>1920</res_width>            <!-- 0 = use source dims -->
//     <res_height>1080</res_height>
//     <out_extension>"mp4"</out_extension>
//     <timestamps>"True"</timestamps>
//     ...
//   </opencv_storage>
//
// Any missing key keeps its Config default; an unreadable file logs a
// warning and falls back to all defaults.

namespace {

void readInt(const cv::FileStorage& fs, const char* key, int& dst) {
	cv::FileNode n = fs[key];
	if (!n.empty() && n.isInt()) dst = static_cast<int>(n);
}
void readBool(const cv::FileStorage& fs, const char* key, bool& dst) {
	cv::FileNode n = fs[key];
	if (n.empty()) return;
	if (n.isString()) {
		std::string s = static_cast<std::string>(n);
		for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		if      (s == "true")  dst = true;
		else if (s == "false") dst = false;
	}
}
void readStr(const cv::FileStorage& fs, const char* key, std::string& dst) {
	cv::FileNode n = fs[key];
	if (!n.empty() && n.isString()) dst = static_cast<std::string>(n);
}

} // anonymous namespace

Config parseSettings(const std::string& xmlPath, VideoInfo* infoToOverride) {
	Config cfg;
	if (xmlPath.empty()) return cfg;

	cv::FileStorage fs;
	try {
		if (!fs.open(xmlPath, cv::FileStorage::READ)) {
			std::cerr << xmlPath << " could not be loaded. Using default settings." << std::endl;
			return cfg;
		}
	} catch (const cv::Exception& e) {
		std::cerr << "Settings parse error in " << xmlPath << ": " << e.what()
		          << ". Using default settings." << std::endl;
		return cfg;
	}

	// Codec: prefer 4cc string when present; fall back to numeric codec_code.
	std::string fourccStr;
	readStr(fs, "4cc", fourccStr);
	if (fourccStr.size() >= 4) {
		cfg.fourccOverride = cv::VideoWriter::fourcc(
			fourccStr[0], fourccStr[1], fourccStr[2], fourccStr[3]);
	} else {
		readInt(fs, "codec_code", cfg.fourccOverride);
	}

	readBool(fs, "detect_source_codec",   cfg.detectSourceCodec);
	readStr (fs, "out_extension",         cfg.extension);
	readInt (fs, "grid_width",            cfg.gridCols);
	readInt (fs, "grid_height",           cfg.gridRows);
	readBool(fs, "dynamic_build",         cfg.dynamicBuild);
	readInt (fs, "target_duration",       cfg.targetDuration);
	readBool(fs, "timestamps",            cfg.timestamps);
	readBool(fs, "timestamp_backing_box", cfg.timestampBox);
	readStr (fs, "font_path",             cfg.fontPath);
	readBool(fs, "verbose_name",          cfg.verboseName);
	readBool(fs, "invert",                cfg.timeVertical);
	readBool(fs, "translate",             cfg.translate);
	readBool(fs, "auto_vr_detect",        cfg.autoVrDetect);
	readBool(fs, "VRsbs_forced",          cfg.vrSideBySideForced);
	readBool(fs, "VRud_forced",           cfg.vrUpDownForced);

	// Color channels: cv::Scalar is BGR
	int r, g, b;
	r = static_cast<int>(cfg.fontColor[2]);
	g = static_cast<int>(cfg.fontColor[1]);
	b = static_cast<int>(cfg.fontColor[0]);
	readInt(fs, "font_red",   r);
	readInt(fs, "font_green", g);
	readInt(fs, "font_blue",  b);
	cfg.fontColor = cv::Scalar(b, g, r);

	r = static_cast<int>(cfg.boxColor[2]);
	g = static_cast<int>(cfg.boxColor[1]);
	b = static_cast<int>(cfg.boxColor[0]);
	readInt(fs, "timestamp_box_red",   r);
	readInt(fs, "timestamp_box_green", g);
	readInt(fs, "timestamp_box_blue",  b);
	cfg.boxColor = cv::Scalar(b, g, r);

	if (infoToOverride) {
		// Treat 0 as "no override" so the probed source dimensions are kept.
		int w = 0, h = 0;
		readInt(fs, "res_width",  w);
		readInt(fs, "res_height", h);
		if (w > 0) infoToOverride->width  = w;
		if (h > 0) infoToOverride->height = h;
	}

	return cfg;
}

// =====================================================================
// VR auto-detection (filename token match)
// =====================================================================

enum class VrDetect { None, SBS, UD };

// Case-insensitive substring search of needle in haystack.
static bool containsCi(const std::string& hay, const std::string& needle) {
	if (needle.empty() || needle.size() > hay.size()) return false;
	for (size_t i = 0; i + needle.size() <= hay.size(); i++) {
		bool ok = true;
		for (size_t j = 0; j < needle.size(); j++) {
			char a = static_cast<char>(std::tolower(static_cast<unsigned char>(hay[i + j])));
			char b = static_cast<char>(std::tolower(static_cast<unsigned char>(needle[j])));
			if (a != b) { ok = false; break; }
		}
		if (ok) return true;
	}
	return false;
}

// Scans the file path/name for tokens commonly used to indicate stereoscopic
// content. Returns SBS, UD, or None. If both an SBS and a UD token are
// present (rare, ambiguous filenames) the first match wins.
static VrDetect detectVrFromFilename(const std::string& path) {
	static const char* sbsTokens[] = {
		"_lr", "_sbs", "-sbs", ".sbs.", "_180_lr", "_360_lr", "lr_180", "lr_360", " sbs"
	};
	static const char* udTokens[] = {
		"_ou", "_tb", "_topbottom", "_top-bottom", "_180_tb", "_360_tb", "tb_180", "tb_360", " ou"
	};
	for (const char* t : sbsTokens) if (containsCi(path, t)) return VrDetect::SBS;
	for (const char* t : udTokens)  if (containsCi(path, t)) return VrDetect::UD;
	return VrDetect::None;
}

// Resolves the runtime VR flags from cfg's user intent and the input path.
// Auto-detection (when enabled) overrides the forced settings only when a
// token is found; otherwise the forced values pass through unchanged.
static void resolveVrMode(Config& cfg, const std::string& inputPath) {
	cfg.vrSideBySide = cfg.vrSideBySideForced;
	cfg.vrUpDown    = cfg.vrUpDownForced;
	if (!cfg.autoVrDetect) return;
	switch (detectVrFromFilename(inputPath)) {
		case VrDetect::SBS: cfg.vrSideBySide = true;  cfg.vrUpDown = false; break;
		case VrDetect::UD:  cfg.vrSideBySide = false; cfg.vrUpDown = true;  break;
		case VrDetect::None: break;  // keep forced values
	}
}

// =====================================================================
// Pure helpers
// =====================================================================

cv::Point cellOriginFor(const GridGeometry& geom, const Config& cfg, int row, int col) {
	int cellX = 0, cellY = 0;
	if (cfg.timeVertical) {
		int frmnum = row * geom.cols + col;
		cellY = geom.cellHeight * (frmnum % geom.rows);
		cellX = geom.cellWidth  * (frmnum / geom.rows);
		if (cfg.vrSideBySide)      cellX = geom.cellWidth  * (frmnum / geom.rows) / 2;
		else if (cfg.vrUpDown)     cellY = geom.cellHeight * (frmnum % geom.rows) / 2;
	}
	else {
		int frmnum = (row * geom.cols) + col;
		cellY = geom.cellHeight * (frmnum / geom.cols);
		cellX = geom.cellWidth  * (frmnum % geom.cols);
		if (cfg.vrSideBySide)      cellX = geom.cellWidth  * (frmnum % geom.cols) / 2;
		else if (cfg.vrUpDown)     cellY = geom.cellHeight * (frmnum / geom.cols) / 2;
	}
	return cv::Point(cellX, cellY);
}

// Native primary-display dimensions (Windows). Used by dynamic grid sizing
// to fit the contact-sheet output to the user's screen.
static cv::Size getDisplayResolution() {
	int w = GetSystemMetrics(SM_CXSCREEN);
	int h = GetSystemMetrics(SM_CYSCREEN);
	if (w <= 0 || h <= 0) { w = 1920; h = 1080; }  // fallback if API call fails
	return cv::Size(w, h);
}

// Dynamic sizing: pick rows×cols and output dimensions so the contact sheet
// fits the native display (height-first, then width) and the output duration
// stays above a per-clip floor.
//
// Duration shaping:
//   minDuration = targetDuration / 2  (hard floor)
//   The search permits any cells count ≤ 200 whose duration ≥ minDuration,
//   and biases scoring toward FEWER cells. The duration therefore approaches
//   minDuration asymptotically only when input length forces the 200-cell
//   cap (or fewer cells would violate aspect); shorter inputs stop earlier.
//
// Throws when only 1 cell fits (source duration is too short to make a
// meaningful contact sheet at the configured target_duration).
static void computeGeometryDynamic(GridGeometry& g, const Config& cfg, const VideoInfo& info) {
	const double inputDurationSec = info.frameCount / info.fps;
	const cv::Size disp = getDisplayResolution();
	const double dispAspect  = static_cast<double>(disp.width) / disp.height;
	const double videoAspect = static_cast<double>(info.width) / info.height;
	const double targetColRowRatio = dispAspect / videoAspect;

	const double targetDur = std::max(1.0, static_cast<double>(cfg.targetDuration));
	const double minDuration = targetDur * 0.5;

	// Cap cells so duration never drops below minDuration; also clamp to 200.
	const int maxCellsForMinDuration = static_cast<int>(std::floor(inputDurationSec / minDuration));
	const int hardMaxCells = std::min(200, maxCellsForMinDuration);

	if (hardMaxCells < 2) {
		throw std::runtime_error(
			"source duration is too short (need at least " +
			std::to_string(static_cast<int>(std::ceil(2.0 * minDuration))) +
			"s for target_duration=" + std::to_string(cfg.targetDuration) + ")");
	}

	// Score components (both unitless relative errors):
	//   ratioErr   — distance from ideal cols/rows for display fit
	//   durErr     — duration above target_duration is penalised; below target is free,
	//                so the search naturally pulls toward the lowest cells count whose
	//                duration ≤ targetDuration (i.e., "preferring fewer cells").
	//   cellsBias  — tiny tiebreaker that prefers fewer cells when scores tie.
	int bestRows = 1, bestCols = 2;
	double bestScore = std::numeric_limits<double>::infinity();
	for (int rows = 1; rows <= hardMaxCells; rows++) {
		for (int cols = 1; cols * rows <= hardMaxCells; cols++) {
			const int cells = rows * cols;
			if (cells < 2) continue;  // 1 cell is not a contact sheet
			const double duration = inputDurationSec / cells;
			const double colRowRatio = static_cast<double>(cols) / rows;
			const double ratioErr = std::abs(colRowRatio - targetColRowRatio) / targetColRowRatio;
			const double durErr   = std::max(0.0, duration - targetDur) / targetDur;
			const double cellsBias = static_cast<double>(cells) / hardMaxCells * 0.01;
			const double score = ratioErr + durErr + cellsBias;
			if (score < bestScore) {
				bestScore = score;
				bestRows = rows;
				bestCols = cols;
			}
		}
	}

	g.rows = bestRows;
	g.cols = bestCols;
	g.cells = g.rows * g.cols;
	if (g.cells < 2) {
		throw std::runtime_error(
			"source duration is too short to produce a multi-cell contact sheet");
	}
	g.framesPerCell = info.frameCount / g.cells;

	// Fit to display: height-first, then width.
	const double outAspect = (static_cast<double>(g.cols) / g.rows) * videoAspect;
	int outW, outH;
	if (outAspect <= dispAspect) {
		outH = disp.height;
		outW = static_cast<int>(std::round(disp.height * outAspect));
	} else {
		outW = disp.width;
		outH = static_cast<int>(std::round(disp.width / outAspect));
	}
	// Snap output dims to integer multiples of grid so cells tile exactly.
	g.cellWidth  = outW / g.cols;
	g.cellHeight = outH / g.rows;
	g.outWidth   = g.cellWidth  * g.cols;
	g.outHeight  = g.cellHeight * g.rows;
}

GridGeometry computeGeometry(const Config& cfg, const VideoInfo& info) {
	GridGeometry g;

	if (cfg.dynamicBuild) {
		computeGeometryDynamic(g, cfg, info);
	}
	else {
		// Static mode: grid dims and output dims come from XML.
		// res_width / res_height are written into info by parseSettings when
		// non-zero; otherwise info still carries the probed source dimensions.
		g.rows = cfg.gridRows;
		g.cols = cfg.gridCols;
		g.cells = g.cols * g.rows;
		g.framesPerCell = info.frameCount / g.cells;
		g.outWidth  = info.width;
		g.outHeight = info.height;
		g.cellWidth  = info.width  / g.cols;
		g.cellHeight = info.height / g.rows;
	}

	g.fontPos = cv::Point(2, g.cellHeight - 4);
	if (cfg.vrSideBySide)
		g.vrFontPos = cv::Point(2 + g.cellWidth / 2, g.cellHeight - 4);
	else if (cfg.vrUpDown)
		g.vrFontPos = cv::Point(2, g.cellHeight - 4 - g.cellHeight / 2);

	return g;
}

std::string buildOutputPath(const std::string& inputPath, const Config& cfg, const VideoInfo& info) {
	std::string out = inputPath;

	std::string affix = "_vish";
	if (cfg.verboseName) {
		affix += "_" + std::to_string(info.width) + "x" + std::to_string(info.height);
		if (cfg.targetDuration > 0)
			affix += "_" + std::to_string(cfg.targetDuration) + "s";
		else
			affix += "_" + std::to_string(cfg.gridRows) + "x" + std::to_string(cfg.gridCols);
		if (cfg.timestamps) affix += "_ts";
	}

	size_t dot = out.find_last_of(".");
	size_t lastSlash = out.find_last_of("\\/");
	bool hasExt = (dot != std::string::npos) &&
	              (lastSlash == std::string::npos || dot > lastSlash);
	if (hasExt) {
		out.insert(dot, affix);
		dot = out.find_last_of(".");
		out = out.substr(0, dot + 1) + cfg.extension;
	}
	else {
		out += affix + "." + cfg.extension;
	}
	return out;
}

// =====================================================================
// Probing
// =====================================================================

VideoInfo probeVideo(const std::string& path) {
	cv::VideoCapture vid(path);
	if (!vid.isOpened())
		throw std::runtime_error("could not open video: " + path);

	VideoInfo info;
	info.fps         = vid.get(cv::CAP_PROP_FPS);
	info.frameCount  = static_cast<int>(vid.get(cv::CAP_PROP_FRAME_COUNT));
	info.width       = static_cast<int>(vid.get(cv::CAP_PROP_FRAME_WIDTH));
	info.height      = static_cast<int>(vid.get(cv::CAP_PROP_FRAME_HEIGHT));
	info.fourcc      = static_cast<int>(vid.get(cv::CAP_PROP_FOURCC));
	return info;
}

// =====================================================================
// Stamper
// =====================================================================

// NOTE: cv::freetype::FreeType2 holds internal FT_Face state and is NOT
// thread-safe. Create one Stamper per thread (do not share across the
// parallel stamp workers in runWritePhase).
class Stamper {
public:
	Stamper(const Config& cfg, const GridGeometry& geom)
		: cfg_(cfg), geom_(geom),
		  ft_(cv::freetype::createFreeType2()),
		  fontPixelHeight_(computeFontPixelHeight(cfg, geom)) {
		ft_->loadFontData(cfg.fontPath, 0);
	}

	void applyToOutputFrame(cv::Mat& outFrame, int outputFrameIdx, double fps) {
		if (!cfg_.timestamps) return;
		for (int row = 0; row < geom_.rows; row++) {
			for (int col = 0; col < geom_.cols; col++) {
				cv::Point origin = cellOriginFor(geom_, cfg_, row, col);
				long long srcIdx = static_cast<long long>(row * geom_.cols + col)
				                   * geom_.framesPerCell + outputFrameIdx;
				double posMsec = ((srcIdx + 1) / fps) * 1000.0;
				if (cfg_.translate)
					stampTranslate(outFrame, posMsec, origin, row, col, outputFrameIdx);
				else
					stampAt(outFrame, posMsec, origin);
			}
		}
	}

private:
	// Picks the timestamp pixel height: cell-height-proportional (matching
	// Hershey PLAIN at scale 1.0 when cellHeight == fontScaleHeight) but
	// clamped to a legible typographic range so the stamp never gets too
	// small to read or so large it dominates the thumbnail.
	static int computeFontPixelHeight(const Config& cfg, const GridGeometry& geom) {
		// Legibility clamp: 8pt to 16pt at 96 DPI → ~11 to ~21 pixels.
		constexpr double DPI = 96.0;
		constexpr double MIN_PT = 8.0;
		constexpr double MAX_PT = 16.0;
		const double minPx = MIN_PT * DPI / 72.0;
		const double maxPx = MAX_PT * DPI / 72.0;

		const double base = geom.cellHeight * 11.0 / cfg.fontScaleHeight;
		const double clamped = std::min(maxPx, std::max(minPx, base));
		return std::max(1, static_cast<int>(std::round(clamped)));
	}

	// Stamps a translate-mode cell. When the cell wraps (overflows the right or
	// bottom edge), stampAt is called for both the visible portion and the
	// wrapped portion so both halves carry a readable timestamp.
	// OpenCV clips draws that extend past the frame boundary, so no explicit
	// width-guard is needed for the narrow visible or wrapped slivers.
	void stampTranslate(cv::Mat& target, double posMsec, cv::Point cellOrigin,
	                    int row, int col, int outputFrameIdx) {
		const float prog = static_cast<float>(outputFrameIdx) / geom_.framesPerCell;

		if (!cfg_.timeVertical) {
			const int csOffset = static_cast<int>(geom_.cellWidth * prog);
			const cv::Point shifted = cellOrigin + cv::Point(csOffset, 0);

			stampAt(target, posMsec, shifted);  // visible portion (clips at right edge)

			if ((shifted.x + geom_.cellWidth) > geom_.outWidth) {
				// Cell wraps: stamp the re-entry portion, keeping the same
				// relative position within the cell as the visible stamp.
				// Virtual origin treats the re-entry as the cell continuing
				// past the right edge, so fontPos lands at shifted.x - outWidth + 2.
				// Row-major layout: loop row == visual row.
				const int wrapY = (row + 1 < geom_.rows)
					? shifted.y + geom_.cellHeight
					: 0;
				const cv::Point wrapOrigin(shifted.x - geom_.outWidth, wrapY);
				stampAt(target, posMsec, wrapOrigin);
			}
		}
		else {
			const int csOffset = static_cast<int>(geom_.cellHeight * prog);
			const cv::Point shifted = cellOrigin + cv::Point(0, csOffset);

			stampAt(target, posMsec, shifted);  // visible portion (clips at bottom edge)

			if ((shifted.y + geom_.cellHeight) > geom_.outHeight) {
				// Same idea as horizontal: virtual origin continues the cell
				// past the bottom edge so fontPos lands at the right y offset.
				// Column-major layout under timeVertical: visual column = frmnum / rows.
				const int visualCol = (row * geom_.cols + col) / geom_.rows;
				const int wrapX = (visualCol + 1 < geom_.cols)
					? shifted.x + geom_.cellWidth
					: 0;
				const cv::Point wrapOrigin(wrapX, shifted.y - geom_.outHeight);
				stampAt(target, posMsec, wrapOrigin);
			}
		}
	}

	void stampAt(cv::Mat& target, double posMsec, cv::Point cellOrigin) {
		int total = static_cast<int>(posMsec);
		int hrs  = total / 3600000;
		int mins = (total % 3600000) / 60000;
		int secs = ((total % 3600000) % 60000) / 1000;

		char buf[16];
		std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", hrs, mins, secs);
		std::string ts(buf);

		const cv::Point pos   = cellOrigin + geom_.fontPos;
		const cv::Point posVR = cellOrigin + geom_.vrFontPos;
		const bool drawSecond = (cfg_.vrSideBySide || cfg_.vrUpDown);

		// FreeType's getTextSize returns true ink metrics, so a tiny pad
		// is enough to cover the antialiasing fringe at any scale.
		int baseline = 0;
		const cv::Size sz = ft_->getTextSize(ts, fontPixelHeight_, -1, &baseline);
		const int pad = 2;

		auto draw = [&](cv::Point anchor) {
			if (cfg_.timestampBox) {
				cv::Point tl(anchor.x - pad,             anchor.y - sz.height - pad);
				cv::Point br(anchor.x + sz.width + pad,  anchor.y + baseline   + pad);
				cv::rectangle(target, tl, br, cfg_.boxColor, cv::FILLED, cv::LINE_AA, 0);
			}
			// thickness=-1 → filled glyphs, antialiased; bottomLeftOrigin=true
			// matches the cv::putText convention used elsewhere (anchor is
			// the baseline-left corner of the text).
			ft_->putText(target, ts, anchor, fontPixelHeight_,
				cfg_.fontColor, -1, cv::LINE_AA, true);
		};
		draw(pos);
		if (drawSecond) draw(posVR);
	}

	const Config& cfg_;
	const GridGeometry& geom_;
	cv::Ptr<cv::freetype::FreeType2> ft_;
	int fontPixelHeight_;
};

// =====================================================================
// Compositor (CPU) — preserved as fallback
// =====================================================================

class Compositor {
public:
	Compositor(const Config& cfg, const GridGeometry& geom)
		: cfg_(cfg), geom_(geom) {}

	void place(cv::Mat& outFrame, const cv::Mat& thumb, int row, int col, int frame) const {
		const cv::Point origin = cellOriginFor(geom_, cfg_, row, col);
		if      (cfg_.translate)    placeTranslate(outFrame, thumb, row, col, frame, origin);
		else if (cfg_.vrUpDown)     placeVrUpDown(outFrame, thumb, origin);
		else if (cfg_.vrSideBySide) placeVrSideBySide(outFrame, thumb, origin);
		else                        placeStraight(outFrame, thumb, origin);
	}

private:
	void placeStraight(cv::Mat& out, const cv::Mat& thumb, cv::Point origin) const {
		cv::Mat dst(out, cv::Rect(origin, cv::Size(geom_.cellWidth, geom_.cellHeight)));
		thumb.copyTo(dst);
	}

	void placeVrUpDown(cv::Mat& out, const cv::Mat& thumb, cv::Point origin) const {
		const int halfH = geom_.cellHeight / 2;

		cv::Mat dstTop(out, cv::Rect(origin, cv::Size(geom_.cellWidth, halfH)));
		cv::Mat srcTop(thumb, cv::Rect(cv::Point(0, 0), dstTop.size()));
		srcTop.copyTo(dstTop);

		cv::Point lower = origin + cv::Point(0, geom_.outHeight / 2);
		cv::Mat dstBot(out, cv::Rect(lower, cv::Size(geom_.cellWidth, halfH)));
		cv::Mat srcBot(thumb, cv::Rect(cv::Point(0, halfH), dstBot.size()));
		srcBot.copyTo(dstBot);
	}

	void placeVrSideBySide(cv::Mat& out, const cv::Mat& thumb, cv::Point origin) const {
		const int halfW = geom_.cellWidth / 2;

		cv::Mat dstL(out, cv::Rect(origin, cv::Size(halfW, geom_.cellHeight)));
		cv::Mat srcL(thumb, cv::Rect(cv::Point(0, 0), dstL.size()));
		srcL.copyTo(dstL);

		cv::Point right = origin + cv::Point(geom_.outWidth / 2, 0);
		cv::Mat dstR(out, cv::Rect(right, cv::Size(halfW, geom_.cellHeight)));
		cv::Mat srcR(thumb, cv::Rect(cv::Point(halfW, 0), dstR.size()));
		srcR.copyTo(dstR);
	}

	void placeTranslate(cv::Mat& out, const cv::Mat& thumb,
	                    int row, int col, int frame, cv::Point origin) const {
		const float prog = static_cast<float>(frame) / geom_.framesPerCell;
		int csOffset;
		cv::Point shifted;
		if (!cfg_.timeVertical) {
			csOffset = static_cast<int>(geom_.cellWidth * prog);
			shifted = origin + cv::Point(csOffset, 0);
		}
		else {
			csOffset = static_cast<int>(geom_.cellHeight * prog);
			shifted = origin + cv::Point(0, csOffset);
		}

		if (!cfg_.timeVertical && (shifted.x + geom_.cellWidth) > geom_.outWidth) {
			cv::Mat dstVis(out, cv::Rect(shifted,
				cv::Point(geom_.outWidth - 1, shifted.y + geom_.cellHeight)));
			cv::Mat srcVis(thumb, cv::Rect(cv::Point(0, 0), dstVis.size()));
			srcVis.copyTo(dstVis);

			// Row-major layout: loop row == visual row
			cv::Point wrapTL = (row + 1 < geom_.rows)
				? cv::Point(0, shifted.y + geom_.cellHeight)
				: cv::Point(0, 0);
			cv::Point wrapBR = wrapTL + cv::Point(csOffset, geom_.cellHeight);
			cv::Mat dstWrap(out, cv::Rect(wrapTL, wrapBR));
			cv::Mat srcWrap(thumb, cv::Rect(cv::Point(geom_.outWidth - shifted.x, 0),
				dstWrap.size()));
			srcWrap.copyTo(dstWrap);
		}
		else if (cfg_.timeVertical && (shifted.y + geom_.cellHeight) > geom_.outHeight) {
			cv::Mat dstVis(out, cv::Rect(shifted,
				cv::Point(shifted.x + geom_.cellWidth, geom_.outHeight - 1)));
			cv::Mat srcVis(thumb, cv::Rect(cv::Point(0, 0), dstVis.size()));
			srcVis.copyTo(dstVis);

			// Column-major layout under timeVertical: visual column = frmnum / rows
			const int visualCol = (row * geom_.cols + col) / geom_.rows;
			cv::Point wrapTL = (visualCol + 1 < geom_.cols)
				? cv::Point(shifted.x + geom_.cellWidth, 0)
				: cv::Point(0, 0);
			cv::Point wrapBR = wrapTL + cv::Point(geom_.cellWidth, csOffset);
			cv::Mat dstWrap(out, cv::Rect(wrapTL, wrapBR));
			cv::Mat srcWrap(thumb, cv::Rect(cv::Point(0, geom_.outHeight - shifted.y),
				dstWrap.size()));
			srcWrap.copyTo(dstWrap);
		}
		else {
			cv::Mat dst(out, cv::Rect(shifted, cv::Size(geom_.cellWidth, geom_.cellHeight)));
			thumb.copyTo(dst);
		}
	}

	const Config& cfg_;
	const GridGeometry& geom_;
};

// =====================================================================
// GpuCompositor — mirrors Compositor using cv::cuda::GpuMat ROIs
// =====================================================================
//
// All pixel copies are enqueued asynchronously on the supplied stream.
// The ROI coordinate arithmetic is identical to the CPU Compositor; only
// the actual memory operations are GPU-side.
//
// Both copyTo calls in the translate wrap paths share the same stream, so
// they are sequenced automatically without any explicit sync between them.

class GpuCompositor {
public:
	GpuCompositor(const Config& cfg, const GridGeometry& geom)
		: cfg_(cfg), geom_(geom) {}

	void place(cv::cuda::GpuMat& out, const cv::cuda::GpuMat& thumb,
	           int row, int col, int frame, cv::cuda::Stream& stream) const {
		const cv::Point origin = cellOriginFor(geom_, cfg_, row, col);
		if      (cfg_.translate)    placeTranslate(out, thumb, row, col, frame, origin, stream);
		else if (cfg_.vrUpDown)     placeVrUpDown(out, thumb, origin, stream);
		else if (cfg_.vrSideBySide) placeVrSideBySide(out, thumb, origin, stream);
		else                        placeStraight(out, thumb, origin, stream);
	}

private:
	void placeStraight(cv::cuda::GpuMat& out, const cv::cuda::GpuMat& thumb,
	                   cv::Point origin, cv::cuda::Stream& stream) const {
		cv::cuda::GpuMat roi(out, cv::Rect(origin, cv::Size(geom_.cellWidth, geom_.cellHeight)));
		thumb.copyTo(roi, stream);
	}

	void placeVrUpDown(cv::cuda::GpuMat& out, const cv::cuda::GpuMat& thumb,
	                   cv::Point origin, cv::cuda::Stream& stream) const {
		const int halfH = geom_.cellHeight / 2;

		cv::cuda::GpuMat dstTop(out, cv::Rect(origin, cv::Size(geom_.cellWidth, halfH)));
		cv::cuda::GpuMat srcTop(thumb, cv::Rect(0, 0, geom_.cellWidth, halfH));
		srcTop.copyTo(dstTop, stream);

		cv::Point lower = origin + cv::Point(0, geom_.outHeight / 2);
		cv::cuda::GpuMat dstBot(out, cv::Rect(lower, cv::Size(geom_.cellWidth, halfH)));
		cv::cuda::GpuMat srcBot(thumb, cv::Rect(0, halfH, geom_.cellWidth, halfH));
		srcBot.copyTo(dstBot, stream);
	}

	void placeVrSideBySide(cv::cuda::GpuMat& out, const cv::cuda::GpuMat& thumb,
	                        cv::Point origin, cv::cuda::Stream& stream) const {
		const int halfW = geom_.cellWidth / 2;

		cv::cuda::GpuMat dstL(out, cv::Rect(origin, cv::Size(halfW, geom_.cellHeight)));
		cv::cuda::GpuMat srcL(thumb, cv::Rect(0, 0, halfW, geom_.cellHeight));
		srcL.copyTo(dstL, stream);

		cv::Point right = origin + cv::Point(geom_.outWidth / 2, 0);
		cv::cuda::GpuMat dstR(out, cv::Rect(right, cv::Size(halfW, geom_.cellHeight)));
		cv::cuda::GpuMat srcR(thumb, cv::Rect(halfW, 0, halfW, geom_.cellHeight));
		srcR.copyTo(dstR, stream);
	}

	// Translate: same wrap-around math as CPU version; pixel ops are GPU.
	void placeTranslate(cv::cuda::GpuMat& out, const cv::cuda::GpuMat& thumb,
	                    int row, int col, int frame, cv::Point origin,
	                    cv::cuda::Stream& stream) const {
		const float prog = static_cast<float>(frame) / geom_.framesPerCell;
		int csOffset;
		cv::Point shifted;
		if (!cfg_.timeVertical) {
			csOffset = static_cast<int>(geom_.cellWidth * prog);
			shifted = origin + cv::Point(csOffset, 0);
		}
		else {
			csOffset = static_cast<int>(geom_.cellHeight * prog);
			shifted = origin + cv::Point(0, csOffset);
		}

		if (!cfg_.timeVertical && (shifted.x + geom_.cellWidth) > geom_.outWidth) {
			cv::Rect visRect(shifted, cv::Point(geom_.outWidth - 1, shifted.y + geom_.cellHeight));
			cv::cuda::GpuMat dstVis(out, visRect);
			cv::cuda::GpuMat srcVis(thumb, cv::Rect(cv::Point(0, 0), dstVis.size()));
			srcVis.copyTo(dstVis, stream);

			// Row-major layout: loop row == visual row
			cv::Point wrapTL = (row + 1 < geom_.rows)
				? cv::Point(0, shifted.y + geom_.cellHeight)
				: cv::Point(0, 0);
			cv::Rect wrapRect(wrapTL, wrapTL + cv::Point(csOffset, geom_.cellHeight));
			cv::cuda::GpuMat dstWrap(out, wrapRect);
			cv::cuda::GpuMat srcWrap(thumb,
				cv::Rect(cv::Point(geom_.outWidth - shifted.x, 0), dstWrap.size()));
			srcWrap.copyTo(dstWrap, stream);
		}
		else if (cfg_.timeVertical && (shifted.y + geom_.cellHeight) > geom_.outHeight) {
			cv::Rect visRect(shifted, cv::Point(shifted.x + geom_.cellWidth, geom_.outHeight - 1));
			cv::cuda::GpuMat dstVis(out, visRect);
			cv::cuda::GpuMat srcVis(thumb, cv::Rect(cv::Point(0, 0), dstVis.size()));
			srcVis.copyTo(dstVis, stream);

			// Column-major layout under timeVertical: visual column = frmnum / rows
			const int visualCol = (row * geom_.cols + col) / geom_.rows;
			cv::Point wrapTL = (visualCol + 1 < geom_.cols)
				? cv::Point(shifted.x + geom_.cellWidth, 0)
				: cv::Point(0, 0);
			cv::Rect wrapRect(wrapTL, wrapTL + cv::Point(geom_.cellWidth, csOffset));
			cv::cuda::GpuMat dstWrap(out, wrapRect);
			cv::cuda::GpuMat srcWrap(thumb,
				cv::Rect(cv::Point(0, geom_.outHeight - shifted.y), dstWrap.size()));
			srcWrap.copyTo(dstWrap, stream);
		}
		else {
			cv::cuda::GpuMat roi(out, cv::Rect(shifted, cv::Size(geom_.cellWidth, geom_.cellHeight)));
			thumb.copyTo(roi, stream);
		}
	}

	const Config& cfg_;
	const GridGeometry& geom_;
};

// =====================================================================
// Progress reporter
// =====================================================================

void reportProgress(const std::string& currentFile, int phase, double progressPct,
                    int fileNum, int numFiles, char** argv,
                    std::chrono::steady_clock::time_point startTime) {
	using namespace std::chrono;

	std::system("cls");

	std::string title = "Video Contact Sheet " + currentFile +
		" (" + std::to_string(fileNum) + "/" + std::to_string(numFiles - 1) + ")";
	SetConsoleTitleA(title.c_str());

	std::cout << "Batch Status: " << std::endl;

	int elapsedSec = static_cast<int>(
		duration_cast<seconds>(steady_clock::now() - startTime).count());
	int remainingSec = (progressPct > 0.0)
		? static_cast<int>((100 - progressPct) * (elapsedSec / progressPct))
		: 0;
	int hrs  = remainingSec / 3600;
	int mins = (remainingSec % 3600) / 60;
	int secs = remainingSec % 60;

	char timeBuf[16], pctBuf[16];
	std::snprintf(timeBuf, sizeof(timeBuf), "%02d:%02d:%02d", hrs, mins, secs);
	std::snprintf(pctBuf,  sizeof(pctBuf),  "%.1f", progressPct);

	for (int i = 1; i < numFiles; i++) {
		std::string name(argv[i]);
		size_t slash = name.find_last_of("\\");
		if (slash != std::string::npos) name = name.substr(slash + 1);

		std::cout << name << ": ";
		if (fileNum > i) std::cout << "Complete" << std::endl;
		else if (fileNum < i) std::cout << "Pending" << std::endl;
		else {
			const char* phaseName = (phase == 0) ? "Building Thumbnail Grid" : "Writing Vish File";
			std::cout << phaseName << " " << pctBuf << "%, "
			          << timeBuf << " (hh:mm:ss) remaining" << std::endl;
		}
	}
}

// =====================================================================
// CPU build phase — decoder thread + bounded ring buffer (fallback path)
// =====================================================================
//
// One dedicated thread reads frames from cv::VideoCapture into a bounded
// ring buffer; the main thread pulls frames off the buffer and runs
// resize + composite. The decoder's libavcodec/system codec work overlaps
// with the main thread's SIMD resize and ROI copy. cv::VideoCapture's
// internal state belongs to a single thread, so decoding cannot be sharded
// further than this.
void runBuildPhaseCpu(cv::VideoCapture& vid, cv::Mat& firstFrame,
                      const Config& cfg, const GridGeometry& geom,
                      std::vector<cv::Mat>& screenshots,
                      const std::string& currentFile, int fileNum, int numFiles, char** argv) {
	Compositor compositor(cfg, geom);
	auto startTime = std::chrono::steady_clock::now();

	constexpr size_t kQueueCap = 6;
	std::deque<cv::Mat> queue;
	std::mutex mtx;
	std::condition_variable cvNotFull, cvNotEmpty;
	bool decodeDone = false;
	bool stopDecoder = false;

	// Seed the queue with firstFrame so the decoder thread can start at frame 1.
	queue.push_back(firstFrame);

	std::thread decoder([&]() {
		cv::Mat tmp;
		while (true) {
			if (!vid.read(tmp) || tmp.empty()) {
				std::lock_guard<std::mutex> lk(mtx);
				decodeDone = true;
				cvNotEmpty.notify_one();
				return;
			}
			cv::Mat owned = tmp.clone();  // VideoCapture reuses its buffer; own the data
			std::unique_lock<std::mutex> lk(mtx);
			cvNotFull.wait(lk, [&]{ return queue.size() < kQueueCap || stopDecoder; });
			if (stopDecoder) return;
			queue.push_back(std::move(owned));
			cvNotEmpty.notify_one();
		}
	});

	cv::Mat thumbFrame;
	bool eofReached = false;

	for (int row = 0; row < geom.rows && !eofReached; row++) {
		for (int col = 0; col < geom.cols && !eofReached; col++) {
			for (int frame = 0; frame < geom.framesPerCell && !eofReached; frame++) {
				cv::Mat grabFrame;
				{
					std::unique_lock<std::mutex> lk(mtx);
					cvNotEmpty.wait(lk, [&]{ return !queue.empty() || decodeDone; });
					if (queue.empty()) { eofReached = true; break; }
					grabFrame = std::move(queue.front());
					queue.pop_front();
					cvNotFull.notify_one();
				}

				cv::resize(grabFrame, thumbFrame,
					cv::Size(geom.cellWidth, geom.cellHeight),
					0, 0, cv::INTER_AREA);
				compositor.place(screenshots[frame], thumbFrame, row, col, frame);
			}

			double pct = 100.0 * (row * geom.cols + col + 1) / geom.cells;
			reportProgress(currentFile, 0, pct, fileNum, numFiles, argv, startTime);
		}
	}

	// Tell the decoder to stop if we exited early (queue may still be full).
	{
		std::lock_guard<std::mutex> lk(mtx);
		stopDecoder = true;
	}
	cvNotFull.notify_all();
	decoder.join();
}

// =====================================================================
// NVDEC surface probe — geometric search for optimal minNumDecodeSurfaces
// =====================================================================
//
// Opens the NVDEC reader at each candidate surface count, decodes
// probeFrames frames (after a short warm-up), and measures decode
// throughput. Stops when the gain from the next step drops below 5%
// (plateau). Returns the last value that still improved meaningfully,
// or -1 if NVDEC is unavailable for this codec.
//
// probeFrames is chosen by the caller relative to totalIter so the
// probe cost is a bounded fraction of the full run time.

static int probeSurfaces(const std::string& path, int probeFrames) {
	static const int kCandidates[] = { 4, 8, 16, 32, 64, 96 };
	int  best    = 0;
	double bestFps = 0.0;

	for (int surfaces : kCandidates) {
		cv::cudacodec::VideoReaderInitParams p;
		p.minNumDecodeSurfaces = surfaces;

		cv::Ptr<cv::cudacodec::VideoReader> r;
		try {
			r = cv::cudacodec::createVideoReader(path, {}, p);
		} catch (const cv::Exception& e) {
			// First-candidate failure means NVDEC can't decode this codec at all.
			if (surfaces == kCandidates[0])
				std::cerr << "[probe] NVDEC unavailable: " << e.what() << std::endl;
			break;
		}
		r->set(cv::cudacodec::ColorFormat::BGR);

		// Warm up: skip a few frames to let the decoder initialize and
		// fill its initial surface pool before we start timing.
		cv::cuda::GpuMat frame;
		for (int w = 0; w < 4 && r->nextFrame(frame); ++w) {}

		auto t0 = std::chrono::steady_clock::now();
		int n = 0;
		while (n < probeFrames && r->nextFrame(frame)) ++n;
		if (n == 0) break;

		double fps = n / std::chrono::duration<double>(
			std::chrono::steady_clock::now() - t0).count();

		char buf[80];
		std::snprintf(buf, sizeof(buf),
			"[probe] surfaces=%-3d  %.1f fps", surfaces, fps);
		std::cerr << buf;

		if (surfaces > 0 && fps < bestFps * 1.05) {
			// Less than 5% gain over previous step — plateau reached.
			// The previous value was the knee of the curve.
			std::cerr << "  (plateau, selecting " << best << ")" << std::endl;
			break;
		}

		best    = surfaces;
		bestFps = fps;
		std::cerr << std::endl;
	}

	return (bestFps > 0.0) ? best : -1;
}

// =====================================================================
// GPU build phase — NVDEC decode + double-buffered CUDA stream pipeline
// =====================================================================
//
// Primary path (NVDEC available):
//   NVDEC hardware decoder → gpuRaw (GPU memory, no PCIe upload)
//   GPU resize: gpuRaw → gpuThumb
//   GPU composite: gpuThumb → gpuOut[frame]
//   NVDEC, resize CUDA cores, and composite CUDA cores are separate
//   hardware units and run concurrently via two streams.
//
// Pipeline at each iteration i, slot cur = i % 2:
//
//   stream[cur] (resize already queued from priming / prev iteration):
//     [resize gpuRaw[cur] → gpuThumb[cur]]   ← already enqueued
//     ← append: →
//     [composite gpuThumb[cur] → gpuOut[frame]]
//
//   CPU calls reader->nextFrame(gpuRaw[next], streams[next]):
//     NVDEC decodes next frame into gpuRaw[next] on streams[next].
//     While CPU waits for NVDEC, stream[cur]'s composite runs on shader cores.
//     Then resize of gpuRaw[next] is enqueued on streams[next].
//
// No waitForCompletion inside the loop — stream ordering handles everything.
//
// Fallback path (codec unsupported by NVDEC):
//   CPU VideoCapture decode → pinned HostMem → async GPU upload → resize → composite.
//   waitForCompletion(stream[next]) is needed before reusing the pinned buffer.

void runBuildPhaseGpu(const std::string& inputPath,
                      const Config& cfg, const GridGeometry& geom,
                      std::vector<cv::Mat>& screenshots,
                      const std::string& currentFile, int fileNum, int numFiles, char** argv) {
	auto startTime = std::chrono::steady_clock::now();
	const cv::Size cellSize(geom.cellWidth, geom.cellHeight);
	const int totalIter = geom.rows * geom.cols * geom.framesPerCell;

	// Shared allocations for both paths
	GpuCompositor gpuComp(cfg, geom);
	cv::cuda::Stream streams[2];
	cv::cuda::GpuMat gpuRaw[2], gpuThumb[2];
	for (int i = 0; i < 2; i++)
		gpuThumb[i].create(geom.cellHeight, geom.cellWidth, CV_8UC3);

	std::vector<cv::cuda::GpuMat> gpuOut(geom.framesPerCell);
	for (auto& g : gpuOut)
		g.create(geom.outHeight, geom.outWidth, CV_8UC3);

	// ---- Probe optimal minNumDecodeSurfaces, then open NVDEC reader ----
	// probeFrames is clamped so the probe never costs more than ~25% of the
	// total run, and skipped entirely when the clip is too short to be useful.
	const int probeFrames = std::min(100, std::max(20, totalIter / 4));
	const int optSurfaces = (totalIter >= 80) ? probeSurfaces(inputPath, probeFrames) : 0;

	cv::Ptr<cv::cudacodec::VideoReader> reader;
	if (optSurfaces >= 0) {
		try {
			cv::cudacodec::VideoReaderInitParams p;
			p.minNumDecodeSurfaces = optSurfaces;
			reader = cv::cudacodec::createVideoReader(inputPath, {}, p);
			reader->set(cv::cudacodec::ColorFormat::BGR);
		} catch (const cv::Exception& e) {
			std::cerr << "[GPU] NVDEC open failed: " << e.what() << std::endl;
			reader.release();
		}
	}

	if (!reader.empty()) {
		// NVDEC path — all frames stay in GPU memory
		if (!reader->nextFrame(gpuRaw[0], streams[0]))
			throw std::runtime_error("GPU reader returned no frames: " + inputPath);
		cv::cuda::resize(gpuRaw[0], gpuThumb[0], cellSize, 0, 0, cv::INTER_AREA, streams[0]);

		bool eofReached = false;
		int i = 0;

		for (int row = 0; row < geom.rows && !eofReached; row++) {
			for (int col = 0; col < geom.cols && !eofReached; col++) {
				for (int frame = 0; frame < geom.framesPerCell && !eofReached; frame++, i++) {
					const int cur  = i % 2;
					const int next = 1 - cur;

					// Composite cur — resize already queued on streams[cur], auto-ordered
					gpuComp.place(gpuOut[frame], gpuThumb[cur], row, col, frame, streams[cur]);

					// Decode next frame directly into GPU memory on streams[next].
					// Runs concurrently with cur's composite on streams[cur].
					if (i + 1 < totalIter) {
						if (!reader->nextFrame(gpuRaw[next], streams[next]))
							eofReached = true;
						else
							cv::cuda::resize(gpuRaw[next], gpuThumb[next], cellSize,
							                 0, 0, cv::INTER_AREA, streams[next]);
					}
				}

				double pct = 100.0 * (row * geom.cols + col + 1) / geom.cells;
				reportProgress(currentFile, 0, pct, fileNum, numFiles, argv, startTime);
			}
		}
	}
	else {
		// Fallback: CPU decode + pinned-memory async upload
		std::cerr << "[GPU] NVDEC unavailable for this codec; using CPU decode + GPU upload."
		          << std::endl;

		cv::VideoCapture vid(inputPath);
		if (!vid.isOpened())
			throw std::runtime_error("cannot open for GPU-upload fallback: " + inputPath);
		cv::Mat firstFrame;
		vid >> firstFrame;
		if (firstFrame.empty())
			throw std::runtime_error("no first frame in: " + inputPath);

		// PAGE_LOCKED buffers enable async upload without CPU blocking
		cv::cuda::HostMem hostBuf[2];
		for (int i = 0; i < 2; i++)
			hostBuf[i] = cv::cuda::HostMem(firstFrame.rows, firstFrame.cols,
			                               firstFrame.type(), cv::cuda::HostMem::PAGE_LOCKED);
		cv::Mat h[2] = { hostBuf[0].createMatHeader(), hostBuf[1].createMatHeader() };

		for (int i = 0; i < 2; i++)
			gpuRaw[i].create(firstFrame.rows, firstFrame.cols, firstFrame.type());

		// Prime slot 0 with firstFrame
		firstFrame.copyTo(h[0]);
		gpuRaw[0].upload(h[0], streams[0]);
		cv::cuda::resize(gpuRaw[0], gpuThumb[0], cellSize, 0, 0, cv::INTER_AREA, streams[0]);

		// Pre-decode frame 1 into slot 1
		cv::Mat tmp;
		bool nextEof = !vid.read(tmp) || tmp.empty();
		if (!nextEof) tmp.copyTo(h[1]);

		bool eofReached = nextEof;
		int i = 0;

		for (int row = 0; row < geom.rows && !eofReached; row++) {
			for (int col = 0; col < geom.cols && !eofReached; col++) {
				for (int frame = 0; frame < geom.framesPerCell && !eofReached; frame++, i++) {
					const int cur  = i % 2;
					const int next = 1 - cur;

					gpuComp.place(gpuOut[frame], gpuThumb[cur], row, col, frame, streams[cur]);

					if (!nextEof && i + 1 < totalIter) {
						gpuRaw[next].upload(h[next], streams[next]);
						cv::cuda::resize(gpuRaw[next], gpuThumb[next], cellSize,
						                 0, 0, cv::INTER_AREA, streams[next]);
						// Sync before reusing hostBuf[next] for the next decode
						streams[next].waitForCompletion();
						nextEof = !vid.read(tmp) || tmp.empty();
						if (!nextEof) tmp.copyTo(h[next]);
					}
					else {
						eofReached = true;
					}
				}

				double pct = 100.0 * (row * geom.cols + col + 1) / geom.cells;
				reportProgress(currentFile, 0, pct, fileNum, numFiles, argv, startTime);
			}
		}
	}

	// Drain both streams, then download assembled output frames to CPU
	streams[0].waitForCompletion();
	streams[1].waitForCompletion();

	for (int f = 0; f < geom.framesPerCell; f++)
		gpuOut[f].download(screenshots[f]);
}

// =====================================================================
// Write phase — stamp and encode assembled output frames
// =====================================================================

// Parallel stamping + sequential encoding.
//
// Worker threads grab frame indices via an atomic counter and stamp them
// independently (each writes to its own cv::Mat slot, so no synchronization
// is needed during the stamp itself). The main thread is the encoder: it
// waits for ready[i], encodes/writes frame i, then advances. The encoder
// can't be parallelized — both cv::VideoWriter and cv::cudacodec::VideoWriter
// are single-stream stateful sinks — but stamping is the bulk of the CPU
// cost when timestamps are enabled and the grid is dense.
//
// nvWriter takes priority when non-empty; cpuWriter is the fallback.
// Stamping is always CPU-side, so frames bound for NVENC are stamped on the
// CPU then uploaded to a GpuMat before encoding.
void runWritePhase(cv::VideoWriter* cpuWriter,
                   cv::Ptr<cv::cudacodec::VideoWriter> nvWriter,
                   std::vector<cv::Mat>& screenshots,
                   const Config& cfg, const GridGeometry& geom, double fps,
                   const std::string& currentFile, int fileNum, int numFiles, char** argv) {
	auto startTime = std::chrono::steady_clock::now();
	const int frameCount = static_cast<int>(screenshots.size());

	// Per-frame ready flags. unique_ptr<atomic[]> avoids vector<atomic> portability quirks.
	std::unique_ptr<std::atomic<bool>[]> ready(new std::atomic<bool>[frameCount]);
	for (int i = 0; i < frameCount; i++) ready[i].store(false, std::memory_order_relaxed);

	std::atomic<int> nextIdx{ 0 };

	// Stamper owns a cv::freetype::FreeType2 which is not thread-safe, so each
	// worker constructs its own. Font load is a few-KB disk read; cheap.
	auto stampWorker = [&]() {
		Stamper stamper(cfg, geom);
		while (true) {
			const int idx = nextIdx.fetch_add(1, std::memory_order_relaxed);
			if (idx >= frameCount) return;
			stamper.applyToOutputFrame(screenshots[idx], idx, fps);
			ready[idx].store(true, std::memory_order_release);
		}
	};

	// Reserve one core for the encoder thread (this thread). Cap at frameCount.
	const unsigned hw = std::thread::hardware_concurrency();
	const int numWorkers = std::max(1, std::min(frameCount,
		static_cast<int>(hw > 1 ? hw - 1 : 1)));
	std::vector<std::thread> workers;
	workers.reserve(numWorkers);
	for (int i = 0; i < numWorkers; i++) workers.emplace_back(stampWorker);

	cv::cuda::GpuMat uploadBuf;
	for (int i = 0; i < frameCount; i++) {
		// Wait for stamping of frame i. Short spin is fine — stamping is usually
		// faster than encoding, so this typically completes without yielding.
		while (!ready[i].load(std::memory_order_acquire))
			std::this_thread::yield();

		if (!nvWriter.empty()) {
			uploadBuf.upload(screenshots[i]);
			nvWriter->write(uploadBuf);
		} else {
			cpuWriter->write(screenshots[i]);
		}
		const double pct = 100.0 * (i + 1) / frameCount;
		reportProgress(currentFile, 1, pct, fileNum, numFiles, argv, startTime);
	}

	for (auto& t : workers) t.join();
}

// =====================================================================
// Per-file orchestration
// =====================================================================

void processFile(const std::string& inputPath, const std::string& settingsPath,
                 int fileNum, int numFiles, char** argv) {
	VideoInfo info = probeVideo(inputPath);
	Config cfg = parseSettings(settingsPath, &info);
	resolveVrMode(cfg, inputPath);
	GridGeometry geom = computeGeometry(cfg, info);
	std::string outputPath = buildOutputPath(inputPath, cfg, info);

	// Prefer NVENC hardware encoding; fall back to CPU VideoWriter when the
	// GPU is absent or the container/codec combination is unsupported.
	cv::Ptr<cv::cudacodec::VideoWriter> nvWriter;
	cv::VideoWriter cpuWriter;
	if (cv::cuda::getCudaEnabledDeviceCount() > 0) {
		try {
			nvWriter = cv::cudacodec::createVideoWriter(
				outputPath,
				cv::Size(geom.outWidth, geom.outHeight),
				cv::cudacodec::Codec::H264,
				info.fps);
		} catch (const cv::Exception& e) {
			std::cerr << "[GPU] NVENC unavailable, using CPU encode: " << e.what() << std::endl;
		}
	}
	if (nvWriter.empty()) {
		// Codec selection:
		//   detectSourceCodec=true  → source fourcc, fall back to codec_code, then to -1 (prompt)
		//   detectSourceCodec=false → codec_code directly, then -1 (prompt)
		int outFourcc;
		if (cfg.detectSourceCodec) {
			outFourcc = (info.fourcc != 0) ? info.fourcc : cfg.fourccOverride;
		} else {
			outFourcc = cfg.fourccOverride;
		}
		if (outFourcc == 0) outFourcc = -1;
		cpuWriter.open(outputPath, outFourcc, info.fps,
			cv::Size(geom.outWidth, geom.outHeight), true);
		if (!cpuWriter.isOpened())
			throw std::runtime_error("cannot open output: " + outputPath +
				" with fourcc " + std::to_string(outFourcc));
	}

	cv::VideoCapture vid(inputPath);
	if (!vid.isOpened())
		throw std::runtime_error("cannot reopen input: " + inputPath);

	cv::Mat firstFrame;
	vid >> firstFrame;
	if (firstFrame.empty())
		throw std::runtime_error("input had no readable first frame: " + inputPath);

	std::vector<cv::Mat> screenshots(geom.framesPerCell);
	for (auto& s : screenshots)
		s.create(geom.outHeight, geom.outWidth, firstFrame.type());

	// Dispatch: GPU pipeline when a CUDA device is present, CPU otherwise.
	// The GPU path opens its own NVDEC reader; release the CPU handle so the
	// file is not held open by two decoders simultaneously.
	if (cv::cuda::getCudaEnabledDeviceCount() > 0) {
		vid.release();
		firstFrame.release();
		runBuildPhaseGpu(inputPath, cfg, geom, screenshots,
			inputPath, fileNum, numFiles, argv);
	}
	else {
		runBuildPhaseCpu(vid, firstFrame, cfg, geom, screenshots,
			inputPath, fileNum, numFiles, argv);
	}

	runWritePhase(nvWriter.empty() ? &cpuWriter : nullptr, nvWriter,
		screenshots, cfg, geom, info.fps,
		inputPath, fileNum, numFiles, argv);
}

// =====================================================================
// main
// =====================================================================

int main(int argc, char* argv[]) {
	// Parse: --settings <xml> | -s <xml>; everything else is a video path.
	// If --settings is absent, fall back to vish.xml next to the executable
	// (parseSettings logs a warning and uses defaults if that's missing too).
	std::string settingsPath;
	std::vector<char*> videoArgs;
	videoArgs.push_back(argv[0]);  // keep argv[0] so progress reporter sees the same shape
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		if ((a == "--settings" || a == "-s") && i + 1 < argc) {
			settingsPath = argv[++i];
		} else {
			videoArgs.push_back(argv[i]);
		}
	}

	if (videoArgs.size() < 2) {
		std::cerr << "Usage: " << argv[0]
		          << " [--settings <settings.xml>] <video1> [video2 ...]" << std::endl;
		return 1;
	}

	if (settingsPath.empty()) {
		std::string exePath(argv[0]);
		size_t slash = exePath.find_last_of("\\/");
		settingsPath = (slash != std::string::npos)
			? exePath.substr(0, slash + 1) + "vish.xml"
			: std::string("vish.xml");
	}

	const int numFiles = static_cast<int>(videoArgs.size());
	char** files = videoArgs.data();
	for (int i = 1; i < numFiles; i++) {
		try {
			processFile(files[i], settingsPath, i, numFiles, files);
		}
		catch (const std::exception& e) {
			std::cerr << "Error on " << files[i] << ": " << e.what() << std::endl;
		}
	}

	return 0;
}
