from model.PUNet_new import PUNet as PUNet_new

def build_model_1(model_name, num_channels):
    if model_name == 'PUNet':
        return PUNet_new(num_channels=num_channels)