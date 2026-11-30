import torch
import copy
from scipy.stats import pearsonr


def _flatten_regression_sequence(predictions, labels):
    """Flatten batch/time dimensions while preserving the output axis."""
    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
        labels = labels.reshape(-1, 1)
    else:
        predictions = predictions.reshape(-1, predictions.shape[-1])
        labels = labels.reshape(-1, labels.shape[-1])
    return predictions, labels


def _output_correlations(predictions, labels):
    predictions, labels = _flatten_regression_sequence(predictions, labels)
    correlations = []
    for output_index in range(predictions.shape[-1]):
        corr, _ = pearsonr(
            predictions[:, output_index], labels[:, output_index]
        )
        correlations.append(corr)
    return correlations

def train(loader, model, optimizer, loss_function, device):
    """
    Train the model for one epoch and compute training loss and Pearson correlation.

    Args:
        loader: DataLoader for training set
        model: PyTorch model
        optimizer: optimizer, e.g., torch.optim.Adam
        loss_function: loss function, e.g., nn.MSELoss()
        device: 'cuda' or 'cpu'

    Returns:
        avg_loss: float, average training loss for the epoch
        epoch_corr: list of float, Pearson correlation per output variable
    """
    model.train()  # set model to training mode
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch_x, batch_y in loader:
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.float().to(device)

        optimizer.zero_grad()  # reset gradients

        # forward pass
        output = model(batch_x)

        # compute loss
        loss = loss_function(output, batch_y)

        # backward pass and optimization
        loss.backward()
        gradient_clip_norm = getattr(model, 'gradient_clip_norm', None)
        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=gradient_clip_norm
            )
        optimizer.step()

        total_loss += loss.item()

        # accumulate predictions and labels for performance metrics
        all_preds.append(output.detach().cpu())
        all_labels.append(batch_y.detach().cpu())

    # concatenate all batches
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    epoch_corr = _output_correlations(all_preds, all_labels)

    avg_loss = total_loss / len(loader)

    return avg_loss, epoch_corr


def train_independent_axis_models(
    loader,
    model,
    optimizers,
    loss_function,
    device,
    active_axes=None,
):
    """Train disjoint single-axis RMN networks without cross-axis gradients.

    Every axis has its own forward graph, scalar MSE, optimizer step, and
    gradient clipping operation.  Processing the axes sequentially also avoids
    retaining all three recurrent backward graphs at the same time.
    """
    axis_models = model.axis_models
    n_axes = len(axis_models)
    if len(optimizers) != n_axes:
        raise ValueError(
            f"Expected {n_axes} axis optimizers, got {len(optimizers)}."
        )
    if active_axes is None:
        active_axes = [True] * n_axes
    if len(active_axes) != n_axes:
        raise ValueError(
            f"Expected {n_axes} active-axis flags, got {len(active_axes)}."
        )

    model.train()
    total_losses = [0.0] * n_axes
    all_preds, all_labels = [], []

    for batch_x, batch_y in loader:
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.float().to(device)
        if batch_y.shape[-1] != n_axes:
            raise ValueError(
                f"Expected {n_axes} target axes, got {batch_y.shape[-1]}."
            )

        batch_predictions = []
        for axis_index, (axis_model, optimizer) in enumerate(
            zip(axis_models, optimizers)
        ):
            target_axis = batch_y[..., axis_index:axis_index + 1]
            if active_axes[axis_index]:
                axis_model.train()
                optimizer.zero_grad()
                prediction_axis = axis_model(batch_x)
                loss_axis = loss_function(prediction_axis, target_axis)
                loss_axis.backward()
                clip_norm = getattr(model, 'gradient_clip_norm', None)
                if clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        axis_model.parameters(), max_norm=clip_norm
                    )
                optimizer.step()
            else:
                axis_model.eval()
                with torch.no_grad():
                    prediction_axis = axis_model(batch_x)
                    loss_axis = loss_function(prediction_axis, target_axis)

            total_losses[axis_index] += loss_axis.item()
            batch_predictions.append(prediction_axis.detach().cpu())

        all_preds.append(torch.cat(batch_predictions, dim=-1))
        all_labels.append(batch_y.detach().cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    axis_losses = [loss / len(loader) for loss in total_losses]
    return axis_losses, _output_correlations(all_preds, all_labels)


def validation(loader, model, loss_function, device):
    """
    Compute validation loss and Pearson correlation for regression task.

    Args:
        loader: DataLoader for validation set
        model: PyTorch model
        loss_function: loss function, e.g., nn.MSELoss()
        device: 'cuda' or 'cpu'

    Returns:
        avg_loss: float, average validation loss
        epoch_corr: list of float, Pearson correlation per output variable
    """
    model.eval()  # set model to evaluation mode
    all_preds, all_labels = [], []

    with torch.no_grad():  # no gradient computation
        for batch_x, batch_y in loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)

            output = model(batch_x)

            # accumulate predictions and labels
            all_preds.append(output.detach().cpu())
            all_labels.append(batch_y.detach().cpu())

    # concatenate all batches
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # compute loss
    loss = loss_function(all_preds, all_labels)
    avg_loss = loss.item()

    epoch_corr = _output_correlations(all_preds, all_labels)

    return avg_loss, epoch_corr


def validation_independent_axis_models(
    loader, model, loss_function, device
):
    """Validate each disjoint axis model with its own scalar MSE."""
    model.eval()
    n_axes = len(model.axis_models)
    total_losses = [0.0] * n_axes
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            if batch_y.shape[-1] != n_axes:
                raise ValueError(
                    f"Expected {n_axes} target axes, got {batch_y.shape[-1]}."
                )

            batch_predictions = []
            for axis_index, axis_model in enumerate(model.axis_models):
                prediction_axis = axis_model(batch_x)
                target_axis = batch_y[..., axis_index:axis_index + 1]
                loss_axis = loss_function(prediction_axis, target_axis)
                total_losses[axis_index] += loss_axis.item()
                batch_predictions.append(prediction_axis.cpu())

            all_preds.append(torch.cat(batch_predictions, dim=-1))
            all_labels.append(batch_y.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    axis_losses = [loss / len(loader) for loss in total_losses]
    return axis_losses, _output_correlations(all_preds, all_labels)

def test(loader, model, device):
    """
    Evaluate the model on test set and compute Pearson correlation.

    Args:
        loader: DataLoader for test set
        model: PyTorch model
        device: 'cuda' or 'cpu'

    Returns:
        epoch_corr: list of float, Pearson correlation per output variable
        all_labels: torch.Tensor, ground truth labels
        all_preds: torch.Tensor, model predictions
    """
    model.eval()  # set model to evaluation mode
    all_preds, all_labels = [], []

    with torch.no_grad():  # disable gradient computation
        for batch_x, batch_y in loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)

            output = model(batch_x)

            all_preds.append(output.detach().cpu())
            all_labels.append(batch_y.detach().cpu())

    # concatenate all batches
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    epoch_corr = _output_correlations(all_preds, all_labels)
    all_preds, all_labels = _flatten_regression_sequence(all_preds, all_labels)
    return epoch_corr, all_labels, all_preds

class EarlyStopping_performance:
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = float('-inf')
        self.counter = 0
        self.best_model_weights = None
        self.best_epoch = 0

    def __call__(self, val_score, model, epoch):
        if val_score > self.best_score + self.min_delta:
            self.best_score = val_score
            self.counter = 0
            self.best_model_weights = copy.deepcopy(model.state_dict())
            self.best_epoch = epoch
            # print(f"Best model updated at epoch {epoch} with score {val_score:.4f}")
        else:
            self.counter += 1

        if self.counter >= self.patience:
            return True
        return False

    def load_best_model(self, model, name=None):
        if self.best_model_weights is not None:
            model.load_state_dict(self.best_model_weights)
            prefix = f"{name}: " if name else ""
            print(
                f"{prefix}loaded best model from epoch {self.best_epoch} "
                f"(Score: {self.best_score:.4f})"
            )
