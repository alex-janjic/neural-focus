#include "LevelMeter.h"

#include "LookAndFeel.h"

namespace nf::ui {

LevelMeter::LevelMeter(juce::String label) : label_(std::move(label)) {
    setTitle(label_ + " level");
    setInterceptsMouseClicks(true, false);
}

void LevelMeter::setLevel(float linear) {
    const float db = linear > 1e-6f ? juce::jlimit(kFloorDb, 6.0f, 20.0f * std::log10(linear)) : kFloorDb;
    // ballistics: fast attack, ~20 dB/s release at 30 Hz refresh
    if (db > displayDb_) displayDb_ = db;
    else displayDb_ = juce::jmax(db, displayDb_ - 0.7f);
    if (db >= peakDb_) { peakDb_ = db; peakHoldFrames_ = 30; }
    else if (--peakHoldFrames_ < 0) peakDb_ = juce::jmax(displayDb_, peakDb_ - 0.9f);
    repaint();
}

void LevelMeter::paint(juce::Graphics& g) {
    const auto b = getLocalBounds().toFloat();
    const float labelW = 52.0f;
    g.setColour(Colours::text.withAlpha(0.85f));
    g.setFont(font(14.0f));
    g.drawText(label_, b.withWidth(labelW).withTrimmedLeft(4.0f), juce::Justification::centredLeft);

    const auto area = b.withTrimmedLeft(labelW + 10.0f);
    const float gap = 3.5f;
    const float segW = (area.getWidth() - gap * (kSegments - 1)) / kSegments;
    const float segH = juce::jmin(13.0f, area.getHeight());
    const float y = area.getCentreY() - segH * 0.5f;
    const float range = -kFloorDb;
    const int lit = juce::roundToInt((displayDb_ - kFloorDb) / range * kSegments);
    const int peakSeg = juce::roundToInt((peakDb_ - kFloorDb) / range * kSegments) - 1;
    for (int i = 0; i < kSegments; ++i) {
        const float segDb = kFloorDb + range * float(i + 1) / kSegments;
        juce::Colour on = segDb > -3.0f ? Colours::meterHigh : (segDb > -14.0f ? Colours::meterMid : Colours::meterLow);
        const bool isOn = i < lit || i == peakSeg;
        g.setColour(isOn ? on : Colours::segmentOff);
        g.fillRoundedRectangle(area.getX() + float(i) * (segW + gap), y, segW, segH, 2.5f);
    }
}

} // namespace nf::ui
