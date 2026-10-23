from torch.utils.data import DataLoader
from src.engine.dataset_dummy import DummyAQIDataset, collate_batch
from src.models.wind_gated_stgnn import WindGatedSTGNN
from src.engine.trainer import Trainer
from src.engine.stress_test import run_sensor_dropout_experiment
from src.engine.uq import mc_dropout_predict
from src.engine.plotting import plot_node_predictions
import torch


def main():
    ds = DummyAQIDataset(num_nodes=24, num_samples=32)
    dl = DataLoader(ds, batch_size=4, collate_fn=collate_batch)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = WindGatedSTGNN(in_features=3, gat_hidden=16, lstm_hidden=16, out_features=1, meteo_dim=2)
    model.to(device)

    # quick stress test
    results = run_sensor_dropout_experiment(model, dl, device=device, dropout_rates=[0.0, 0.2, 0.5], mc_samples=16)
    print('stress results:', results)

    # plot predictions+uncertainty for first batch
    x_seq, node_coords, wind_dir_seq, meteo_forecast, y_true = next(iter(dl))
    x_seq = x_seq.to(device); node_coords = node_coords.to(device); wind_dir_seq = wind_dir_seq.to(device); meteo_forecast = meteo_forecast.to(device)
    mean, var = mc_dropout_predict(model, {
        'x_seq': x_seq,
        'node_coords': node_coords,
        'wind_dir_seq': wind_dir_seq,
        'meteo_forecast': meteo_forecast
    }, n_samples=32)

    # use first sample in batch
    plot_node_predictions(0, mean[0][..., 0], y_true[0], var[0][..., 0], out_path='predictions.png')
    print('Saved predictions.png')


if __name__ == '__main__':
    main()
