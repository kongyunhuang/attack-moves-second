# params_prelane

The package parameters without the success model's lane term. The reference values in synthetic.json were computed by the JavaScript version of the analysis with these parameters, so test_engine.py and test_stage3.py load them: with lane_coef absent the engine must reproduce that JavaScript bit for bit.
