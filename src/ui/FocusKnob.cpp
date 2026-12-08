#include "FocusKnob.h"

#include "LookAndFeel.h"

namespace nf::ui {

namespace {
constexpr float kStart = juce::MathConstants<float>::pi * 1.25f;
constexpr float kEnd = juce::MathConstants<float>::pi * 2.75f;
constexpr int kTicks = 49;

juce::Point<float> polar(juce::Point<float> c, float r, float angle) {
    return {c.x + r * std::sin(angle), c.y - r * std::cos(angle)};
}
} // namespace

FocusKnob::FocusKnob() : juce::Slider(juce::Slider::RotaryHorizontalVerticalDrag, juce::Slider::NoTextBox) {
    setRotaryParameters(kStart, kEnd, true);
    setRange(0.0, 100.0, 0.1);
    setDoubleClickReturnValue(true, 75.0);
    setMouseDragSensitivity(220);
    setVelocityBasedMode(false);
    setScrollWheelEnabled(true);
    setWantsKeyboardFocus(false);
    setTitle("Voice Focus");
    setTooltip("Voice Focus strength. 0% passes your microphone through unchanged; 100% applies "
               "the full neural enhancement. Drag, scroll or double-click to reset to 75%.");
    startTimerHz(60);
}

void FocusKnob::setActiveLook(bool active) { activeTarget_ = active ? 1.0f : 0.0f; }
void FocusKnob::mouseEnter(const juce::MouseEvent& e) { hoverTarget_ = 1.0f; juce::Slider::mouseEnter(e); }
void FocusKnob::mouseExit(const juce::MouseEvent& e) { hoverTarget_ = 0.0f; juce::Slider::mouseExit(e); }

void FocusKnob::timerCallback() {
    const float h = hoverTarget_ > 0.5f || isMouseButtonDown() ? 1.0f : 0.0f;
    const float nh = hover_ + (h - hover_) * 0.18f;
    const float na = activeMix_ + (activeTarget_ - activeMix_) * 0.15f;
    if (std::abs(nh - hover_) > 0.001f || std::abs(na - activeMix_) > 0.001f) {
        hover_ = nh;
        activeMix_ = na;
        repaint();
    }
}

void FocusKnob::paint(juce::Graphics& g) {
    const auto b = getLocalBounds().toFloat();
    const float size = juce::jmin(b.getWidth(), b.getHeight());
    const auto c = b.getCentre();
    const float s = size / 230.0f;                 // design scale (230 px reference)
    const float value = float((getValue() - getMinimum()) / (getMaximum() - getMinimum()));
    const float valueAngle = kStart + value * (kEnd - kStart);

    auto mixCol = [&](juce::Colour active) {
        const auto grey = juce::Colour(0xff6b6f77);
        return grey.interpolatedWith(active, activeMix_);
    };

    // ---- tick ring
    const float rTick = 108.0f * s;
    for (int i = 0; i < kTicks; ++i) {
        const float t = float(i) / float(kTicks - 1);
        const float a = kStart + t * (kEnd - kStart);
        const bool major = i % 6 == 0;
        const float len = (major ? 11.0f : 6.0f) * s;
        const bool lit = t <= value + 1e-4f;
        juce::Colour col = lit ? mixCol(Colours::accent).withAlpha(0.55f + 0.45f * (major ? 1.0f : 0.8f))
                               : juce::Colour(0xff3a3d44).withAlpha(major ? 0.95f : 0.8f);
        g.setColour(col);
        g.drawLine(juce::Line<float>(polar(c, rTick - len, a), polar(c, rTick, a)), (major ? 2.4f : 1.5f) * s);
    }

    // ---- value arc: background + blue->mint gradient segments
    const float rArc = 86.0f * s, arcW = 6.5f * s;
    juce::Path bgArc;
    bgArc.addCentredArc(c.x, c.y, rArc, rArc, 0.0f, kStart, kEnd, true);
    g.setColour(juce::Colour(0xff26292f));
    g.strokePath(bgArc, juce::PathStrokeType(arcW, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    if (value > 0.0005f) {
        // glow
        juce::Path glow;
        glow.addCentredArc(c.x, c.y, rArc, rArc, 0.0f, kStart, valueAngle, true);
        g.setColour(mixCol(Colours::accent).withAlpha(0.06f + 0.08f * hover_));
        g.strokePath(glow, juce::PathStrokeType(arcW * 3.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        const int segs = juce::jmax(2, int(value * 140.0f));
        for (int i = 0; i < segs; ++i) {
            const float t0 = float(i) / float(segs), t1 = float(i + 1) / float(segs);
            const float a0 = kStart + t0 * (valueAngle - kStart), a1 = kStart + t1 * (valueAngle - kStart) + 0.004f;
            const float pos = (t0 * value);              // colour follows absolute position on the dial
            juce::Path seg;
            seg.addCentredArc(c.x, c.y, rArc, rArc, 0.0f, a0, a1, true);
            g.setColour(mixCol(Colours::accentBlue.interpolatedWith(Colours::accent, juce::jlimit(0.0f, 1.0f, pos * 1.25f))));
            const bool cap = (i == 0 || i == segs - 1);
            g.strokePath(seg, juce::PathStrokeType(arcW, juce::PathStrokeType::curved,
                                                   cap ? juce::PathStrokeType::rounded : juce::PathStrokeType::butt));
        }
    }

    // ---- knob body
    const float rKnob = 66.0f * s;
    {
        juce::DropShadow(juce::Colours::black.withAlpha(0.55f), int(18 * s), {0, int(6 * s)})
            .drawForPath(g, [&] { juce::Path p; p.addEllipse(c.x - rKnob, c.y - rKnob, 2 * rKnob, 2 * rKnob); return p; }());
        juce::ColourGradient body(juce::Colour(0xff3b3f47), c.x - rKnob * 0.35f, c.y - rKnob * 0.55f,
                                  juce::Colour(0xff1b1d22), c.x + rKnob * 0.4f, c.y + rKnob * 0.9f, true);
        g.setGradientFill(body);
        g.fillEllipse(c.x - rKnob, c.y - rKnob, 2 * rKnob, 2 * rKnob);
        g.setColour(juce::Colour(0xff0c0d10));
        g.drawEllipse(c.x - rKnob, c.y - rKnob, 2 * rKnob, 2 * rKnob, 1.6f * s);
        const float rInner = rKnob - 6.0f * s;
        g.setColour(juce::Colours::white.withAlpha(0.05f + 0.03f * hover_));
        g.drawEllipse(c.x - rInner, c.y - rInner, 2 * rInner, 2 * rInner, 1.0f * s);
    }

    // ---- indicator
    g.setColour(mixCol(Colours::accent));
    g.drawLine(juce::Line<float>(polar(c, rKnob - 22.0f * s, valueAngle), polar(c, rKnob - 10.0f * s, valueAngle)), 3.2f * s);

    // ---- read-out
    g.setColour(Colours::text.withAlpha(0.6f + 0.4f * activeMix_));
    g.setFont(font(44.0f * s, true));
    g.drawText(juce::String(juce::roundToInt(getValue())) + "%",
               juce::Rectangle<float>(c.x - rKnob, c.y - 30.0f * s, 2 * rKnob, 46.0f * s), juce::Justification::centred);
    g.setColour(Colours::textMuted);
    g.setFont(font(11.0f * s).withExtraKerningFactor(0.32f));
    g.drawText("STRENGTH", juce::Rectangle<float>(c.x - rKnob, c.y + 20.0f * s, 2 * rKnob, 16.0f * s), juce::Justification::centred);
}

} // namespace nf::ui
