#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

namespace nf::ui {

// Large "Voice Focus" rotary control: tick ring, gradient value arc, machined knob body
// and centred percentage read-out. Value range 0..100 (percent).
class FocusKnob final : public juce::Slider, private juce::Timer {
public:
    FocusKnob();
    void paint(juce::Graphics&) override;
    void setActiveLook(bool active);
    void mouseEnter(const juce::MouseEvent&) override;
    void mouseExit(const juce::MouseEvent&) override;

private:
    void timerCallback() override;
    float hover_ = 0.0f, hoverTarget_ = 0.0f;
    float activeMix_ = 1.0f, activeTarget_ = 1.0f;
};

} // namespace nf::ui
