#include "PluginProcessor.h"
#include "PluginEditor.h"

#include "inference/ModelLoader.h"

namespace nf {

static constexpr const char* kModelFile = "dpdfnet2_48khz_hr.nfm";

juce::AudioProcessorValueTreeState::ParameterLayout NeuralFocusProcessor::createLayout() {
    juce::AudioProcessorValueTreeState::ParameterLayout layout;
    layout.add(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID{ParamIDs::strength, 1}, "Voice Focus",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.1f), 75.0f,
        juce::AudioParameterFloatAttributes()
            .withLabel("%")
            .withStringFromValueFunction([](float v, int) { return juce::String(juce::roundToInt(v)) + "%"; })
            .withValueFromStringFunction([](const juce::String& s) { return s.trimCharactersAtEnd("% ").getFloatValue(); })));
    layout.add(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{ParamIDs::bypass, 1}, "Bypass", false));
    return layout;
}

NeuralFocusProcessor::NeuralFocusProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts_(*this, nullptr, "NeuralFocus", createLayout()) {
    strength_ = apvts_.getRawParameterValue(ParamIDs::strength);
    bypassParam_ = dynamic_cast<juce::AudioParameterBool*>(apvts_.getParameter(ParamIDs::bypass));

    // Model loading happens once per instance, here on the message thread, never on the audio thread.
    std::vector<uint8_t> bytes;
    std::string err;
    const std::string dir = bundleResourcesDirectory();
    if (dir.empty()) {
        modelError_ = "could not locate plug-in bundle resources";
    } else if (!readVerifiedFile(dir + "/" + kModelFile, NF_MODEL_SHA256, bytes, err)) {
        modelError_ = err;
    } else {
        try {
            if (!model_.load(bytes.data(), bytes.size(), err)) modelError_ = "model failed to load: " + err;
        } catch (const std::exception& e) {   // e.g. std::bad_alloc: never let it escape into the host
            modelError_ = std::string("model failed to load: ") + e.what();
        }
    }
}

NeuralFocusProcessor::~NeuralFocusProcessor() = default;

bool NeuralFocusProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    const auto in = layouts.getMainInputChannelSet();
    const auto out = layouts.getMainOutputChannelSet();
    if (in != out) return false;
    return out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo();
}

void NeuralFocusProcessor::prepareToPlay(double sampleRate, int) {
    preparedChannels_ = juce::jlimit(1, AudioEngine::kMaxChannels, getTotalNumInputChannels());
    const bool ok = engine_.prepare(sampleRate, preparedChannels_, &model_);
    supported_.store(ok);
    setLatencySamples(ok ? engine_.latencySamples() : 0);
}

void NeuralFocusProcessor::releaseResources() {}

void NeuralFocusProcessor::reset() {
    // Host transport reset (AU Reset): drop delayed audio and recurrent state. Never concurrent
    // with processBlock.
    if (supported_.load()) engine_.reset();
}

void NeuralFocusProcessor::runEngine(juce::AudioBuffer<float>& buffer, bool forceBypass) {
    juce::ScopedNoDenormals noDenormals;
    const int numIn = getTotalNumInputChannels();
    for (int c = numIn; c < getTotalNumOutputChannels(); ++c) buffer.clear(c, 0, buffer.getNumSamples());
    if (!supported_.load(std::memory_order_relaxed) || buffer.getNumSamples() == 0) return;
    const int nch = juce::jmin(preparedChannels_, buffer.getNumChannels(), numIn);
    if (nch <= 0) return;
    // Offline bounces must never trade quality for speed: wall-clock overload fallback is for live use only.
    engine_.setOverloadProtection(!isNonRealtime());
    const bool bypassed = forceBypass || bypassParam_->get();
    engine_.process(buffer.getArrayOfWritePointers(), nch, buffer.getNumSamples(),
                    strength_->load(std::memory_order_relaxed) / 100.0f, bypassed);
}

void NeuralFocusProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) {
    runEngine(buffer, false);
}

void NeuralFocusProcessor::processBlockBypassed(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) {
    // Host bypass keeps the reported latency and cross-fades, so there is no jump in timing.
    runEngine(buffer, true);
}

juce::AudioProcessorEditor* NeuralFocusProcessor::createEditor() { return new NeuralFocusEditor(*this); }

void NeuralFocusProcessor::getStateInformation(juce::MemoryBlock& destData) {
    auto st = apvts_.copyState();
    st.setProperty("pluginVersion", NF_VERSION_STRING, nullptr);
    if (auto xml = st.createXml()) copyXmlToBinary(*xml, destData);
}

void NeuralFocusProcessor::setStateInformation(const void* data, int sizeInBytes) {
    if (auto xml = getXmlFromBinary(data, sizeInBytes))
        if (xml->hasTagName(apvts_.state.getType())) apvts_.replaceState(juce::ValueTree::fromXml(*xml));
}

} // namespace nf

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new nf::NeuralFocusProcessor(); }
