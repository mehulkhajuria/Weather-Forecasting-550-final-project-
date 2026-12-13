"""Satellite-only entry point: three GOES values plus three masks, never numerical tensors."""
from comparison_experiments import main

if __name__ == '__main__':
    main(default_stage='satellite')
