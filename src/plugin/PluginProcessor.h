#pragma once

#include <juce_audio_processors/juce_audio_processors.h>

#include "audio/AudioEngine.h"
#include "inference/DpdfnetEnhancer.h"

#include <atomic>
#include <string>

namespace nf {

namespace ParamIDs {
inline constexpr const char* strength = "strength";
inline constexpr const char* bypass = "bypass";
}

class NeuralFocusProcessor final : public juce::AudioProcessor {
public:
    NeuralFocusProcessor();
    ~NeuralFocusProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    void reset() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    void processBlockBypassed(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    using AudioProcessor::processBlock;
    using AudioProcessor::processBlockBypassed;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "Neural Focus"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return "Default"; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;
    juce::AudioProcessorParameter* getBypassParameter() const override { return bypassParam_; }

    juce::AudioProcessorValueTreeState& state() { return apvts_; }
    const EngineStats& stats() const { return engine_.stats(); }
    bool modelLoaded() const { return model_.isLoaded(); }
    juce::String modelStatus() const { return juce::String(modelError_); }
    juce::String modelName() const { return model_.isLoaded() ? juce::String(model_.modelName()) : juce::String("model unavailable"); }
    bool sampleRateSupported() const { return supported_.load(); }
    double currentSampleRate() const { return engine_.sampleRate(); }
    uint64_t modelFailures() const { return model_.failureCount(); }

    static juce::AudioProcessorValueTreeState::ParameterLayout createLayout();

private:
    void runEngine(juce::AudioBuffer<float>&, bool forceBypass);

    juce::AudioProcessorValueTreeState apvts_;
    std::atomic<float>* strength_ = nullptr;
    juce::AudioParameterBool* bypassParam_ = nullptr;

    DpdfnetEnhancer model_;
    AudioEngine engine_;
    std::string modelError_;
    std::atomic<bool> supported_{false};
    int preparedChannels_ = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(NeuralFocusProcessor)
};

} // namespace nf
