#include "PluginEditor.h"

namespace nf {

using namespace ui;

// ------------------------------------------------------------------------------- power button
PowerButton::PowerButton() : juce::Button("Power") {
    setClickingTogglesState(false);
    setTitle("Power");
    setTooltip("Turn Neural Focus on or off (bypass). Latency stays constant so there is no timing jump.");
}

void PowerButton::paintButton(juce::Graphics& g, bool highlighted, bool down) {
    const auto b = getLocalBounds().toFloat().reduced(1.5f);
    const bool on = getToggleState();
    const auto col = on ? Colours::power : Colours::textDim;
    if (on) {
        g.setColour(col.withAlpha(highlighted ? 0.16f : 0.08f));
        g.fillEllipse(b);
    } else if (highlighted) {
        g.setColour(juce::Colours::white.withAlpha(0.05f));
        g.fillEllipse(b);
    }
    g.setColour(col.withAlpha(down ? 0.7f : 1.0f));
    g.drawEllipse(b, 1.6f);

    const auto c = b.getCentre();
    const float r = b.getWidth() * 0.2f;
    juce::Path arc;
    arc.addCentredArc(c.x, c.y, r, r, 0.0f, juce::MathConstants<float>::pi * 0.22f, juce::MathConstants<float>::pi * 1.78f, true);
    g.strokePath(arc, juce::PathStrokeType(2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    g.drawLine(c.x, c.y - r * 1.25f, c.x, c.y - r * 0.15f, 2.0f);
}

void DiagnosticsOverlay::paint(juce::Graphics& g) {
    const auto box = getLocalBounds().toFloat();
    g.setColour(Colours::panel.withAlpha(0.98f));
    g.fillRoundedRectangle(box, 10.0f);
    g.setColour(Colours::divider);
    g.drawRoundedRectangle(box.reduced(0.5f), 10.0f, 1.0f);
    g.setColour(Colours::text);
    g.setFont(juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 12.0f, juce::Font::plain)));
    g.drawMultiLineText(text_, 14, 24, getWidth() - 28);
}

// ------------------------------------------------------------------------------- editor
NeuralFocusEditor::NeuralFocusEditor(NeuralFocusProcessor& p) : AudioProcessorEditor(&p), proc_(p) {
    setLookAndFeel(&lnf_);
    setOpaque(true);
    setTitle("Neural Focus");

    addAndMakeVisible(knob_);
    slider_.setSliderStyle(juce::Slider::LinearHorizontal);
    slider_.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
    slider_.setDoubleClickReturnValue(true, 75.0);
    slider_.setTitle("Voice Focus slider");
    slider_.setTooltip("From Natural (original microphone) to Maximum (full neural enhancement).");
    addAndMakeVisible(slider_);
    addAndMakeVisible(power_);
    addAndMakeVisible(inMeter_);
    addAndMakeVisible(outMeter_);
    addChildComponent(diagnostics_);
    inMeter_.setTooltip("Measured microphone input level.");
    outMeter_.setTooltip("Measured enhanced output level.");

    auto& st = proc_.state();
    knobAttach_ = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(st, ParamIDs::strength, knob_);
    sliderAttach_ = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(st, ParamIDs::strength, slider_);
    bypassAttach_ = std::make_unique<juce::ParameterAttachment>(
        *st.getParameter(ParamIDs::bypass), [this](float v) {
            bypassed_ = v >= 0.5f;
            power_.setToggleState(!bypassed_, juce::dontSendNotification);
            knob_.setActiveLook(!bypassed_);
            repaint();
        });
    bypassAttach_->sendInitialUpdate();
    power_.onClick = [this] { bypassAttach_->setValueAsCompleteGesture(bypassed_ ? 0.0f : 1.0f); };

    setSize(kWidth, kHeight);
    startTimerHz(30);
    timerCallback();
}

NeuralFocusEditor::~NeuralFocusEditor() {
    stopTimer();
    setLookAndFeel(nullptr);
}

juce::String NeuralFocusEditor::statusText(juce::Colour& colour) const {
    if (!proc_.modelLoaded()) { colour = Colours::warning; return "Model unavailable"; }
    if (!proc_.sampleRateSupported()) { colour = Colours::warning; return "Unsupported sample rate"; }
    if (bypassed_) { colour = Colours::textMuted; return "Bypassed"; }
    {
        // Inference (~1 ms) lands in one callback every 10 ms; periods under ~2.5 ms risk dropouts.
        const int blk = proc_.stats().maxBlock.load();
        const double sr = proc_.currentSampleRate();
        if (blk > 0 && sr > 0 && 1000.0 * blk / sr < 2.5) { colour = Colours::warning; return "Buffer too small"; }
    }
    if (!proc_.stats().modelActive.load()) { colour = Colours::warning; return "Starting"; }
    colour = Colours::power;
    return "Active";
}

juce::String NeuralFocusEditor::diagnosticsText() const {
    const auto& s = proc_.stats();
    const double sr = proc_.currentSampleRate();
    const int lat = proc_.getLatencySamples();
    juce::String t;
    t << "Model: " << proc_.modelName() << (proc_.modelLoaded() ? "" : " (" + proc_.modelStatus() + ")") << "\n"
      << "Sample rate: " << juce::String(sr, 0) << " Hz   Latency: " << lat << " samples ("
      << juce::String(1000.0 * lat / juce::jmax(1.0, sr), 1) << " ms)\n"
      << "Host block: " << (s.maxBlock.load() > 0 ? juce::String(s.minBlock.load()) + "-" + juce::String(s.maxBlock.load()) : juce::String("-"))
      << " samples   Hops: " << juce::String((juce::int64) s.hops.load()) << "\n"
      << "Inference: last " << juce::String(s.lastHopMs.load(), 2) << " ms, max " << juce::String(s.maxHopMs.load(), 2) << " ms per 10 ms hop\n"
      << "Model faults: " << juce::String((juce::int64) proc_.modelFailures()) << "   Overloads: " << juce::String((juce::int64) s.overloads.load())
      << "   Underruns: " << juce::String((juce::int64) s.underruns.load()) << "   Non-finite: " << juce::String((juce::int64) s.nonFinite.load());
    return t;
}

void NeuralFocusEditor::timerCallback() {
    const auto& s = proc_.stats();
    inMeter_.setLevel(s.inputPeak.load());
    outMeter_.setLevel(s.outputPeak.load());

    juce::Colour col;
    const auto st = statusText(col);
    juce::String red;
    if (!bypassed_ && s.reductionValid.load() && s.modelActive.load()) {
        const float db = s.reductionDb.load();
        red = db >= 0.5f ? juce::String(db, 1) + " dB noise removed" : juce::String("No noise detected");
    }
    const double sr = proc_.currentSampleRate();
    juce::String info = proc_.modelName() + juce::String(juce::CharPointer_UTF8("  \xc2\xb7  "));
    info << (proc_.sampleRateSupported() ? juce::String(1000.0 * proc_.getLatencySamples() / juce::jmax(1.0, sr), 1) + " ms latency" : juce::String("pass-through"));
    if (diagnostics_.isVisible()) diagnostics_.setText(diagnosticsText());
    if (st != status_ || col != statusColour_ || red != reduction_ || info != footerInfo_) {
        status_ = st;
        statusColour_ = col;
        reduction_ = red;
        footerInfo_ = info;
        repaint();
    }
}

void NeuralFocusEditor::mouseUp(const juce::MouseEvent& e) {
    if (versionArea_.contains(e.getPosition())) {
        diagnostics_.setText(diagnosticsText());
        diagnostics_.setVisible(!diagnostics_.isVisible());
    }
}

void NeuralFocusEditor::resized() {
    power_.setBounds(kWidth - 56, 21, 38, 38);
    knob_.setBounds(kWidth / 2 - 125, 60, 250, 250);
    slider_.setBounds(73, 299, kWidth - 146, 48);
    inMeter_.setBounds(30, 395, kWidth - 54, 22);
    outMeter_.setBounds(30, 423, kWidth - 54, 22);
    versionArea_ = {kWidth - 90, kHeight - 40, 80, 30};
    diagnostics_.setBounds(30, 300, kWidth - 60, 160);
}

void NeuralFocusEditor::paint(juce::Graphics& g) {
    const auto b = getLocalBounds().toFloat();
    // background: graphite with a subtle top-down gradient
    g.setGradientFill(juce::ColourGradient(Colours::backgroundTop, 0, 0, Colours::background, 0, b.getHeight() * 0.6f, false));
    g.fillAll();

    // header
    g.setColour(Colours::text);
    g.setFont(font(26.0f, true));
    g.drawText("neural focus.", 18, 18, 300, 30, juce::Justification::centredLeft);
    g.setColour(Colours::textMuted);
    g.setFont(font(12.5f).withExtraKerningFactor(0.04f));
    g.drawText("AI SPEECH ENHANCEMENT", 19, 44, 300, 20, juce::Justification::centredLeft);

    // status pill (left of the power button)
    {
        g.setFont(font(12.5f));
        const int tw = juce::GlyphArrangement::getStringWidthInt(g.getCurrentFont(), status_);
        const auto pill = juce::Rectangle<float>(float(kWidth - 70 - tw - 26), 29.0f, float(tw + 26), 22.0f);
        g.setColour(statusColour_.withAlpha(0.10f));
        g.fillRoundedRectangle(pill, 11.0f);
        g.setColour(statusColour_);
        g.fillEllipse(pill.getX() + 9.0f, pill.getCentreY() - 3.0f, 6.0f, 6.0f);
        g.setColour(statusColour_.interpolatedWith(Colours::text, 0.35f));
        g.drawText(status_, pill.withTrimmedLeft(19.0f).toNearestInt(), juce::Justification::centredLeft);
        if (reduction_.isNotEmpty()) {
            g.setColour(Colours::textMuted);
            g.setFont(font(12.0f));
            g.drawText(reduction_, juce::Rectangle<float>(float(kWidth - 18 - 240), 64.0f, 240.0f, 18.0f), juce::Justification::centredRight);
        }
    }

    // knob caption + slider labels
    g.setColour(Colours::text);
    g.setFont(font(16.5f));
    g.drawText("Voice Focus", 0, 278, kWidth, 22, juce::Justification::centred);
    g.setColour(Colours::textMuted);
    g.setFont(font(14.0f));
    g.drawText("Natural", 73, 342, 120, 20, juce::Justification::centredLeft);
    g.drawText("Maximum", kWidth - 73 - 120, 342, 120, 20, juce::Justification::centredRight);

    // meter panel
    g.setColour(Colours::panel);
    g.fillRoundedRectangle(18.0f, 386.0f, float(kWidth - 36), 68.0f, 12.0f);

    // divider
    g.setColour(Colours::divider);
    g.fillRect(18.0f, 477.0f, float(kWidth - 36), 1.0f);

    // footer: local processing shield
    {
        const float x = 20.0f, y = 506.0f, w = 13.0f, h = 15.0f;
        juce::Path shield;
        shield.startNewSubPath(x + w * 0.5f, y - h * 0.5f);
        shield.lineTo(x + w, y - h * 0.3f);
        shield.lineTo(x + w, y + h * 0.05f);
        shield.quadraticTo(x + w, y + h * 0.35f, x + w * 0.5f, y + h * 0.5f);
        shield.quadraticTo(x, y + h * 0.35f, x, y + h * 0.05f);
        shield.lineTo(x, y - h * 0.3f);
        shield.closeSubPath();
        g.setColour(Colours::accent);
        g.strokePath(shield, juce::PathStrokeType(1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        juce::Path tick;
        tick.startNewSubPath(x + w * 0.28f, y + h * 0.02f);
        tick.lineTo(x + w * 0.45f, y + h * 0.18f);
        tick.lineTo(x + w * 0.74f, y - h * 0.16f);
        g.strokePath(tick, juce::PathStrokeType(1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }
    g.setColour(Colours::textMuted);
    g.setFont(font(13.5f));
    g.drawText("100% local processing", 42, 496, 220, 20, juce::Justification::centredLeft);
    g.setColour(Colours::textDim);
    g.setFont(font(12.5f));
    g.drawText(footerInfo_, 0, 496, kWidth, 20, juce::Justification::centred);
    g.drawText("v" NF_VERSION_STRING, kWidth - 140, 496, 122, 20, juce::Justification::centredRight);
}

} // namespace nf
