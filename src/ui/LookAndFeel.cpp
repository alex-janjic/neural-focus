#include "LookAndFeel.h"

namespace nf::ui {

juce::Font font(float height, bool bold) {
    return juce::Font(juce::FontOptions(".AppleSystemUIFont", height, bold ? juce::Font::bold : juce::Font::plain));
}

juce::Font fontMedium(float height) {
    return juce::Font(juce::FontOptions(".AppleSystemUIFont", "Medium", height));
}

NeuralFocusLookAndFeel::NeuralFocusLookAndFeel() {
    setColour(juce::ResizableWindow::backgroundColourId, Colours::background);
    setColour(juce::Label::textColourId, Colours::text);
    setColour(juce::TooltipWindow::backgroundColourId, Colours::panel);
    setColour(juce::TooltipWindow::textColourId, Colours::text);
    setColour(juce::TooltipWindow::outlineColourId, Colours::divider);
}

void NeuralFocusLookAndFeel::drawLinearSlider(juce::Graphics& g, int x, int y, int w, int h, float sliderPos, float, float,
                                              juce::Slider::SliderStyle, juce::Slider& slider) {
    const auto bounds = juce::Rectangle<float>(float(x), float(y), float(w), float(h));
    const float trackH = 24.0f;
    auto track = bounds.withSizeKeepingCentre(bounds.getWidth(), trackH);
    g.setColour(Colours::track);
    g.fillRoundedRectangle(track, trackH * 0.5f);
    g.setColour(juce::Colours::white.withAlpha(0.025f));
    g.drawRoundedRectangle(track.reduced(0.5f), trackH * 0.5f, 1.0f);

    const float r = 10.0f;
    const float cx = juce::jlimit(track.getX() + r + 2.0f, track.getRight() - r - 2.0f, sliderPos);
    const float cy = track.getCentreY();
    const bool hot = slider.isMouseOverOrDragging();
    // soft shadow + thumb
    g.setColour(juce::Colours::black.withAlpha(0.35f));
    g.fillEllipse(cx - r, cy - r + 1.5f, 2 * r, 2 * r);
    g.setColour(juce::Colours::white.withAlpha(slider.isEnabled() ? 1.0f : 0.4f));
    g.fillEllipse(cx - r, cy - r, 2 * r, 2 * r);
    if (hot) {
        g.setColour(Colours::accent.withAlpha(0.35f));
        g.drawEllipse(cx - r - 3.0f, cy - r - 3.0f, 2 * r + 6.0f, 2 * r + 6.0f, 1.5f);
    }
}

void NeuralFocusLookAndFeel::drawTooltip(juce::Graphics& g, const juce::String& text, int width, int height) {
    const auto b = juce::Rectangle<float>(0, 0, float(width), float(height));
    g.setColour(Colours::panel);
    g.fillRoundedRectangle(b, 6.0f);
    g.setColour(Colours::divider);
    g.drawRoundedRectangle(b.reduced(0.5f), 6.0f, 1.0f);
    g.setColour(Colours::text);
    g.setFont(font(12.5f));
    g.drawFittedText(text, b.reduced(10, 6).toNearestInt(), juce::Justification::centredLeft, 8);
}

juce::Rectangle<int> NeuralFocusLookAndFeel::getTooltipBounds(const juce::String& tipText, juce::Point<int> screenPos,
                                                              juce::Rectangle<int> parentArea) {
    juce::AttributedString s;
    s.append(tipText, font(12.5f));
    juce::TextLayout tl;
    tl.createLayoutWithBalancedLineLengths(s, 360.0f);
    const int w = int(tl.getWidth()) + 22, h = int(tl.getHeight()) + 14;
    return juce::Rectangle<int>(screenPos.x > parentArea.getCentreX() ? screenPos.x - (w + 12) : screenPos.x + 24,
                                screenPos.y > parentArea.getCentreY() ? screenPos.y - (h + 6) : screenPos.y + 6, w, h)
        .constrainedWithin(parentArea);
}

} // namespace nf::ui
