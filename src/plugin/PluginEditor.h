#pragma once

#include <juce_audio_processors/juce_audio_processors.h>

#include "PluginProcessor.h"
#include "ui/FocusKnob.h"
#include "ui/LevelMeter.h"
#include "ui/LookAndFeel.h"

namespace nf {

class PowerButton final : public juce::Button {
public:
    PowerButton();
    void paintButton(juce::Graphics&, bool highlighted, bool down) override;
};

class DiagnosticsOverlay final : public juce::Component {
public:
    DiagnosticsOverlay() { setInterceptsMouseClicks(true, false); }
    void setText(const juce::String& t) { if (t != text_) { text_ = t; repaint(); } }
    void paint(juce::Graphics&) override;
    void mouseUp(const juce::MouseEvent&) override { setVisible(false); }
private:
    juce::String text_;
};

class NeuralFocusEditor final : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit NeuralFocusEditor(NeuralFocusProcessor&);
    ~NeuralFocusEditor() override;

    void paint(juce::Graphics&) override;
    void resized() override;
    void mouseUp(const juce::MouseEvent&) override;

    static constexpr int kWidth = 764;
    static constexpr int kHeight = 535;

private:
    void timerCallback() override;
    juce::String statusText(juce::Colour& colour) const;
    juce::String diagnosticsText() const;

    NeuralFocusProcessor& proc_;
    ui::NeuralFocusLookAndFeel lnf_;
    ui::FocusKnob knob_;
    juce::Slider slider_;
    PowerButton power_;
    ui::LevelMeter inMeter_{"INPUT"}, outMeter_{"OUTPUT"};
    juce::TooltipWindow tooltips_{this, 600};

    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> knobAttach_, sliderAttach_;
    std::unique_ptr<juce::ParameterAttachment> bypassAttach_;
    bool bypassed_ = false;

    juce::String status_, reduction_, footerInfo_;
    juce::Colour statusColour_;
    DiagnosticsOverlay diagnostics_;
    juce::Rectangle<int> versionArea_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(NeuralFocusEditor)
};

} // namespace nf
