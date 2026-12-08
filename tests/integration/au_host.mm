// nf_auhost: native Audio Unit test host for the INSTALLED Neural Focus component.
//
// Loads aufx/Nfoc/Nfcs through AudioToolbox (exactly like Wave Link / any AU host) and
// verifies discovery, instantiation, model availability inside the installed bundle,
// latency reporting, bit-exact latency alignment, real enhancement, bypass, parameter
// automation, state save/restore, multiple simultaneous instances, the Cocoa UI and unload.
//
// usage: nf_auhost --speech tests/audio/ref_noisy_48k.wav [--snapshot ui.png] [--json results.json]
#import <AppKit/AppKit.h>
#import <AudioToolbox/AudioToolbox.h>
#import <AudioUnit/AUCocoaUIView.h>
#import <CoreAudioKit/CoreAudioKit.h>

#include "WavFile.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int gFailures = 0;
std::vector<std::string> gLog;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    gLog.push_back(std::string(ok ? "PASS: " : "FAIL: ") + what);
    if (!ok) ++gFailures;
}

const AudioComponentDescription kDesc = {kAudioUnitType_Effect, 'Nfoc', 'Nfcs', 0, 0};

struct Source {
    const std::vector<std::vector<float>>* data = nullptr;
    size_t pos = 0;
};

OSStatus inputProc(void* ref, AudioUnitRenderActionFlags*, const AudioTimeStamp*, UInt32, UInt32 frames, AudioBufferList* io) {
    auto* s = static_cast<Source*>(ref);
    for (UInt32 b = 0; b < io->mNumberBuffers; ++b) {
        auto* dst = static_cast<float*>(io->mBuffers[b].mData);
        const auto& ch = (*s->data)[std::min<size_t>(b, s->data->size() - 1)];
        for (UInt32 i = 0; i < frames; ++i) dst[i] = s->pos + i < ch.size() ? ch[s->pos + i] : 0.0f;
    }
    return noErr;
}

struct Unit {
    AudioUnit au = nullptr;
    Source src;
    double sr = 48000;
    int channels = 2;
    double sampleTime = 0;

    bool open(double rate, int ch) {
        sr = rate;
        channels = ch;
        AudioComponent comp = AudioComponentFindNext(nullptr, &kDesc);
        if (!comp || AudioComponentInstanceNew(comp, &au) != noErr) return false;
        AudioStreamBasicDescription f{};
        f.mSampleRate = rate;
        f.mFormatID = kAudioFormatLinearPCM;
        f.mFormatFlags = kAudioFormatFlagsNativeFloatPacked | kAudioFormatFlagIsNonInterleaved;
        f.mBytesPerPacket = 4; f.mFramesPerPacket = 1; f.mBytesPerFrame = 4; f.mChannelsPerFrame = UInt32(ch); f.mBitsPerChannel = 32;
        if (AudioUnitSetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &f, sizeof f) != noErr) return false;
        if (AudioUnitSetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 0, &f, sizeof f) != noErr) return false;
        UInt32 maxFrames = 4096;
        AudioUnitSetProperty(au, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxFrames, sizeof maxFrames);
        AURenderCallbackStruct cb{inputProc, &src};
        if (AudioUnitSetProperty(au, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof cb) != noErr) return false;
        return AudioUnitInitialize(au) == noErr;
    }
    void close() {
        if (au) { AudioUnitUninitialize(au); AudioComponentInstanceDispose(au); au = nullptr; }
    }
    int latencySamples() const {
        Float64 lat = 0;
        UInt32 sz = sizeof lat;
        AudioUnitGetProperty(au, kAudioUnitProperty_Latency, kAudioUnitScope_Global, 0, &lat, &sz);
        return int(std::lround(lat * sr));
    }
    AudioUnitParameterID paramId(const char* name) const {
        UInt32 sz = 0;
        AudioUnitGetPropertyInfo(au, kAudioUnitProperty_ParameterList, kAudioUnitScope_Global, 0, &sz, nullptr);
        std::vector<AudioUnitParameterID> ids(sz / sizeof(AudioUnitParameterID));
        AudioUnitGetProperty(au, kAudioUnitProperty_ParameterList, kAudioUnitScope_Global, 0, ids.data(), &sz);
        for (auto id : ids) {
            AudioUnitParameterInfo info{};
            UInt32 isz = sizeof info;
            AudioUnitGetProperty(au, kAudioUnitProperty_ParameterInfo, kAudioUnitScope_Global, id, &info, &isz);
            char buf[256] = {};
            if (info.cfNameString) CFStringGetCString(info.cfNameString, buf, sizeof buf, kCFStringEncodingUTF8);
            if (std::string(buf) == name) return id;
        }
        return 0xffffffff;
    }
    float paramMax(AudioUnitParameterID id) const {
        AudioUnitParameterInfo info{};
        UInt32 isz = sizeof info;
        AudioUnitGetProperty(au, kAudioUnitProperty_ParameterInfo, kAudioUnitScope_Global, id, &info, &isz);
        return info.maxValue;
    }
    // percent 0..100 mapped onto the host-visible parameter range reported by the plug-in
    void setParam(AudioUnitParameterID id, float pct) { AudioUnitSetParameter(au, id, kAudioUnitScope_Global, 0, pct / 100.0f * paramMax(id), 0); }
    float getPercent(AudioUnitParameterID id) const { return getParam(id) / paramMax(id) * 100.0f; }
    float getParam(AudioUnitParameterID id) const { AudioUnitParameterValue v = 0; AudioUnitGetParameter(au, id, kAudioUnitScope_Global, 0, &v); return v; }

    // Renders the whole input with the given frame-count schedule; returns per-channel output.
    std::vector<std::vector<float>> render(const std::vector<std::vector<float>>& in, const std::vector<UInt32>& sizes) {
        src.data = &in;
        src.pos = 0;
        const size_t n = in[0].size();
        std::vector<std::vector<float>> out(size_t(channels), std::vector<float>(n, 0.0f));
        size_t si = 0;
        std::vector<char> ablMem(sizeof(AudioBufferList) + sizeof(AudioBuffer) * size_t(channels));
        auto* abl = reinterpret_cast<AudioBufferList*>(ablMem.data());
        while (src.pos < n) {
            const UInt32 frames = UInt32(std::min<size_t>(sizes[si++ % sizes.size()], n - src.pos));
            abl->mNumberBuffers = UInt32(channels);
            for (int c = 0; c < channels; ++c) {
                abl->mBuffers[c].mNumberChannels = 1;
                abl->mBuffers[c].mDataByteSize = frames * 4;
                abl->mBuffers[c].mData = out[size_t(c)].data() + src.pos;
            }
            AudioTimeStamp ts{};
            ts.mFlags = kAudioTimeStampSampleTimeValid;
            ts.mSampleTime = sampleTime;
            AudioUnitRenderActionFlags flags = 0;
            if (AudioUnitRender(au, &flags, &ts, 0, frames, abl) != noErr) { std::printf("AudioUnitRender failed\n"); break; }
            sampleTime += frames;
            src.pos += frames;
        }
        return out;
    }
};

std::vector<UInt32> randomSizes(uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<UInt32> d(1, 2048);
    std::vector<UInt32> v(2000);
    for (auto& x : v) x = d(rng);
    return v;
}

std::vector<float> signal(size_t n, double sr, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd;
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) x[i] = 0.25f * float(std::sin(2 * M_PI * 310.0 * double(i) / sr)) + 0.05f * nd(rng);
    return x;
}

double rms(const std::vector<float>& x, size_t from) {
    double s = 0;
    for (size_t i = from; i < x.size(); ++i) s += double(x[i]) * x[i];
    return std::sqrt(s / double(std::max<size_t>(1, x.size() - from)));
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    @autoreleasepool {
        std::string speechPath, snapshot, jsonPath;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--speech" && i + 1 < argc) speechPath = argv[++i];
            else if (a == "--snapshot" && i + 1 < argc) snapshot = argv[++i];
            else if (a == "--json" && i + 1 < argc) jsonPath = argv[++i];
        }
        nf::Wav speech;
        std::string err;
        if (speechPath.empty() || !nf::readWav(speechPath, speech, err)) { std::fprintf(stderr, "need --speech WAV (48 kHz)\n"); return 2; }

        // ---- discovery
        AudioComponent comp = AudioComponentFindNext(nullptr, &kDesc);
        check(comp != nullptr, "component aufx/Nfoc/Nfcs is registered with macOS");
        if (!comp) return 1;
        CFStringRef cfName = nullptr;
        AudioComponentCopyName(comp, &cfName);
        char name[256] = {};
        if (cfName) { CFStringGetCString(cfName, name, sizeof name, kCFStringEncodingUTF8); CFRelease(cfName); }
        UInt32 version = 0;
        AudioComponentGetVersion(comp, &version);
        check(std::string(name) == "Neural Focus: Neural Focus", std::string("component name '") + name + "'");
        check(version == 0x00010000, "component version 1.0.0");

        // ---- per sample-rate / channel layout
        for (double sr : {48000.0, 96000.0, 44100.0}) {
            for (int ch : {2, 1}) {
                const std::string tag = std::to_string(int(sr)) + " Hz " + (ch == 2 ? "stereo" : "mono");
                Unit u;
                check(u.open(sr, ch), "instantiate + initialize @ " + tag);
                const int L = u.latencySamples();
                check(L > 0 && L < int(sr * 0.07), "reports latency " + std::to_string(L) + " samples (" + std::to_string(1000.0 * L / sr) + " ms) @ " + tag);
                const auto strength = u.paramId("Voice Focus");
                check(strength != 0xffffffff, "parameter 'Voice Focus' exposed @ " + tag);

                // 0 %: output must be the input delayed by exactly the reported latency
                u.setParam(strength, 0.0f);
                std::vector<std::vector<float>> in;
                for (int c = 0; c < ch; ++c) in.push_back(signal(size_t(sr * 1.5), sr, uint32_t(c + 1)));
                auto out = u.render(in, randomSizes(7));
                double maxErr = 0;
                for (int c = 0; c < ch; ++c)
                    for (size_t i = size_t(L); i < in[0].size(); ++i) maxErr = std::max(maxErr, double(std::fabs(out[size_t(c)][i] - in[size_t(c)][i - size_t(L)])));
                check(maxErr == 0.0, "0% strength = input delayed by reported latency, bit-exact, random block sizes @ " + tag);

                // bypass property: same alignment
                UInt32 one = 1;
                u.setParam(strength, 100.0f);
                AudioUnitSetProperty(u.au, kAudioUnitProperty_BypassEffect, kAudioUnitScope_Global, 0, &one, sizeof one);
                auto byp = u.render(in, {512});
                double maxErrB = 0;
                for (size_t i = size_t(L) + size_t(sr * 0.05); i < in[0].size(); ++i) maxErrB = std::max(maxErrB, double(std::fabs(byp[0][i] - in[0][i - size_t(L)])));
                check(maxErrB == 0.0, "host bypass keeps latency and passes delayed input @ " + tag);
                UInt32 zero = 0;
                AudioUnitSetProperty(u.au, kAudioUnitProperty_BypassEffect, kAudioUnitScope_Global, 0, &zero, sizeof zero);

                // 100 %: stationary noise is strongly attenuated -> the neural model is running
                std::vector<std::vector<float>> noise(static_cast<size_t>(ch));
                std::mt19937 rng(3);
                std::normal_distribution<float> nd;
                for (auto& c : noise) { c.resize(size_t(sr * 3)); for (auto& v : c) v = 0.05f * nd(rng); }
                auto den = u.render(noise, {256});
                const double nr = 20 * std::log10(rms(noise[0], size_t(sr)) / std::max(1e-12, rms(den[0], size_t(sr))));
                check(nr > 15.0, "neural model active inside installed bundle: white noise reduced by " + std::to_string(nr) + " dB @ " + tag);
                bool finite = true;
                for (auto& c : den) for (float v : c) finite &= std::isfinite(v);
                check(finite, "output finite @ " + tag);
                u.close();
            }
        }

        // ---- speech at 48 kHz: real enhancement with automation of the strength parameter
        {
            Unit u;
            u.open(48000, 1);
            const auto id = u.paramId("Voice Focus");
            std::vector<std::vector<float>> in = {speech.data[0]};
            u.setParam(id, 100.0f);
            auto full = u.render(in, randomSizes(11));
            check(rms(full[0], 0) > 0.2 * rms(in[0], 0), "speech preserved at 100% (output level " + std::to_string(rms(full[0], 0)) + ")");
            // automation: ramp strength while rendering
            u.close();
            Unit v;
            v.open(48000, 1);
            v.src.data = &in;
            std::vector<std::vector<float>> out(1, std::vector<float>(in[0].size()));
            bool finite = true;
            for (size_t pos = 0; pos < in[0].size(); pos += 256) {
                v.setParam(id, float((pos / 256) % 101));
                std::vector<std::vector<float>> part = {std::vector<float>(in[0].begin() + long(pos), in[0].begin() + long(std::min(pos + 256, in[0].size())))};
                auto o = v.render(part, {256});
                for (float s : o[0]) finite &= std::isfinite(s);
            }
            check(finite, "parameter automation during rendering keeps output finite");
            v.close();
        }

        // ---- state save / restore
        {
            Unit a, b;
            a.open(48000, 2);
            b.open(48000, 2);
            const auto id = a.paramId("Voice Focus");
            a.setParam(id, 33.0f);
            CFPropertyListRef plist = nullptr;
            UInt32 sz = sizeof plist;
            const OSStatus s1 = AudioUnitGetProperty(a.au, kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global, 0, &plist, &sz);
            const OSStatus s2 = plist ? AudioUnitSetProperty(b.au, kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global, 0, &plist, sizeof plist) : -1;
            check(s1 == noErr && s2 == noErr && std::fabs(b.getPercent(id) - 33.0f) < 0.11f,
                  "state save/restore via ClassInfo (restored Voice Focus = " + std::to_string(b.getPercent(id)) + " %)");
            AudioUnitParameterStringFromValue sv{id, nullptr, nullptr};
            AudioUnitParameterValue v75 = 0.75f * a.paramMax(id);
            sv.inValue = &v75;
            UInt32 svs = sizeof sv;
            AudioUnitGetProperty(a.au, kAudioUnitProperty_ParameterStringFromValue, kAudioUnitScope_Global, 0, &sv, &svs);
            char txt[64] = {};
            if (sv.outString) { CFStringGetCString(sv.outString, txt, sizeof txt, kCFStringEncodingUTF8); CFRelease(sv.outString); }
            check(std::string(txt) == "75%", std::string("parameter display text for 75% is '") + txt + "'");
            if (plist) CFRelease(plist);
            a.close();
            b.close();
        }

        // ---- multiple simultaneous instances
        {
            std::vector<std::vector<float>> in = {speech.data[0], speech.data[0]};
            Unit solo;
            solo.open(48000, 2);
            solo.setParam(solo.paramId("Voice Focus"), 75.0f);
            auto ref = solo.render(in, {512});
            solo.close();
            std::vector<Unit> units(4);
            for (auto& u : units) { u.open(48000, 2); u.setParam(u.paramId("Voice Focus"), 75.0f); u.src.data = &in; }
            std::vector<std::vector<std::vector<float>>> outs(4, std::vector<std::vector<float>>(2, std::vector<float>(in[0].size())));
            for (size_t pos = 0; pos < in[0].size(); pos += 512) {
                for (size_t k = 0; k < units.size(); ++k) {
                    std::vector<std::vector<float>> part(2);
                    for (int c = 0; c < 2; ++c) part[size_t(c)].assign(in[size_t(c)].begin() + long(pos), in[size_t(c)].begin() + long(std::min(pos + 512, in[0].size())));
                    auto o = units[k].render(part, {512});
                    for (int c = 0; c < 2; ++c) std::copy(o[size_t(c)].begin(), o[size_t(c)].end(), outs[k][size_t(c)].begin() + long(pos));
                }
            }
            bool same = true;
            for (auto& o : outs) for (size_t i = 0; i < ref[0].size(); ++i) same &= (o[0][i] == ref[0][i]);
            check(same, "4 simultaneous instances are independent and match a solo instance");
            for (auto& u : units) u.close();
        }

        // ---- Cocoa UI
        {
            [NSApplication sharedApplication];
            Unit u;
            u.open(48000, 2);
            UInt32 sz = 0;
            Boolean writable = false;
            OSStatus st = AudioUnitGetPropertyInfo(u.au, kAudioUnitProperty_CocoaUI, kAudioUnitScope_Global, 0, &sz, &writable);
            bool viewOk = false;
            if (st == noErr && sz > 0) {
                std::vector<char> mem(sz);
                auto* info = reinterpret_cast<AudioUnitCocoaViewInfo*>(mem.data());
                AudioUnitGetProperty(u.au, kAudioUnitProperty_CocoaUI, kAudioUnitScope_Global, 0, info, &sz);
                NSURL* url = (__bridge_transfer NSURL*) info->mCocoaAUViewBundleLocation;
                NSString* cls = (__bridge_transfer NSString*) info->mCocoaAUViewClass[0];
                NSBundle* bundle = [NSBundle bundleWithURL:url];
                Class factoryClass = [bundle classNamed:cls];
                id<AUCocoaUIBase> factory = [[factoryClass alloc] init];
                NSView* view = [factory uiViewForAudioUnit:u.au withSize:NSMakeSize(0, 0)];
                if (view) {
                    const NSSize s = view.frame.size;
                    NSWindow* win = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, s.width, s.height)
                                                                styleMask:NSWindowStyleMaskBorderless backing:NSBackingStoreBuffered defer:NO];
                    win.releasedWhenClosed = NO;
                    [win setContentView:view];
                    // feed audio so the meters show real levels while the UI runs
                    std::vector<std::vector<float>> in = {speech.data[0], speech.data[0]};
                    u.src.data = &in;
                    for (int frame = 0; frame < 45; ++frame) {
                        std::vector<std::vector<float>> part(2);
                        const size_t pos = (size_t(frame) * 1600) % (in[0].size() - 1600);
                        for (int c = 0; c < 2; ++c) part[size_t(c)].assign(in[0].begin() + long(pos), in[0].begin() + long(pos + 1600));
                        u.render(part, {512});
                        [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:1.0 / 30]];
                    }
                    [view layoutSubtreeIfNeeded];
                    [view display];
                    viewOk = s.width >= 700 && s.height >= 500;
                    check(viewOk, "Cocoa UI created (" + std::to_string(int(s.width)) + "x" + std::to_string(int(s.height)) + ")");
                    if (!snapshot.empty()) {
                        NSBitmapImageRep* rep = [view bitmapImageRepForCachingDisplayInRect:view.bounds];
                        [view cacheDisplayInRect:view.bounds toBitmapImageRep:rep];
                        NSData* png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
                        check([png writeToFile:[NSString stringWithUTF8String:snapshot.c_str()] atomically:YES], "UI snapshot written to " + snapshot);
                    }
                    [win setContentView:nil];
                    [win close];
                }
            }
            if (!viewOk) check(false, "Cocoa UI could not be created");
            u.close();
        }

        // ---- repeated load/unload
        {
            bool ok = true;
            for (int i = 0; i < 10; ++i) { Unit u; ok &= u.open(i % 2 ? 96000 : 48000, 2); u.close(); }
            check(ok, "10x instantiate/initialize/dispose cycles");
        }

        std::printf("\n%s: %d failure(s)\n", gFailures ? "FAILED" : "ALL PASSED", gFailures);
        if (!jsonPath.empty()) {
            FILE* f = std::fopen(jsonPath.c_str(), "w");
            if (f) {
                std::fprintf(f, "{\n  \"failures\": %d,\n  \"checks\": [\n", gFailures);
                for (size_t i = 0; i < gLog.size(); ++i) {
                    std::string s = gLog[i];
                    for (auto& ch : s) if (ch == '"') ch = '\'';
                    std::fprintf(f, "    \"%s\"%s\n", s.c_str(), i + 1 < gLog.size() ? "," : "");
                }
                std::fprintf(f, "  ]\n}\n");
                std::fclose(f);
            }
        }
        return gFailures ? 1 : 0;
    }
}
