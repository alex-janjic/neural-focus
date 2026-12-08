#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

namespace nf::ui {

namespace Colours {
inline const juce::Colour background{0xff111318};
inline const juce::Colour backgroundTop{0xff15181e};
inline const juce::Colour panel{0xff1a1c21};
inline const juce::Colour track{0xff202227};
inline const juce::Colour segmentOff{0xff2a2d33};
inline const juce::Colour divider{0xff24272d};
inline const juce::Colour text{0xfff2f3f5};
inline const juce::Colour textMuted{0xff8d9199};
inline const juce::Colour textDim{0xff5d6169};
inline const juce::Colour accent{0xff8ad9c1};       // mint / teal
inline const juce::Colour accentBlue{0xff5585c0};
inline const juce::Colour power{0xff3aa856};
inline const juce::Colour meterLow{0xff6a9e86};
inline const juce::Colour meterMid{0xff95bb8a};
inline const juce::Colour meterHigh{0xffd98b6a};
inline const juce::Colour warning{0xffe0a458};
} // namespace Colours

juce::Font font(float height, bool bold = false);
juce::Font fontMedium(float height);

class NeuralFocusLookAndFeel final : public juce::LookAndFeel_V4 {
public:
    NeuralFocusLookAndFeel();
    void drawLinearSlider(juce::Graphics&, int x, int y, int w, int h, float sliderPos, float minPos, float maxPos,
                          juce::Slider::SliderStyle, juce::Slider&) override;
    juce::Font getLabelFont(juce::Label&) override { return font(13.0f); }
    void drawTooltip(juce::Graphics&, const juce::String& text, int width, int height) override;
    juce::Rectangle<int> getTooltipBounds(const juce::String& tipText, juce::Point<int> screenPos, juce::Rectangle<int> parentArea) override;
};

} // namespace nf::ui
