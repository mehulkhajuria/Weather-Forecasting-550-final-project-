"""Ten-channel GOES/physical-rainfall overlay entry point; requires causal OOF artifacts."""
from comparison_experiments import main

if __name__ == '__main__':
    main(default_stage='overlay')
