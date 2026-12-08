#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

namespace nf::ui {

// Segmented horizontal level meter fed with measured linear levels (no synthetic data).
class LevelMeter final : public juce::Component, public juce::SettableTooltipClient {
public:
    explicit LevelMeter(juce::String label);
    // level: linear amplitude (peak-ish); called at the UI refresh rate
    void setLevel(float linear);
    void paint(juce::Graphics&) override;

    static constexpr int kSegments = 28;
    static constexpr float kFloorDb = -60.0f;

private:
    juce::String label_;
    float displayDb_ = kFloorDb;
    float peakDb_ = kFloorDb;
    int peakHoldFrames_ = 0;
};

} // namespace nf::ui
