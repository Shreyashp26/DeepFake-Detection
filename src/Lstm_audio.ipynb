{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "cb45abe8-c84d-4960-b44e-1f1a5ed2ce80",
   "metadata": {},
   "outputs": [],
   "source": [
    "from tensorflow.keras.models import Sequential\n",
    "from tensorflow.keras.layers import LSTM, Dense, Dropout\n",
    "from tensorflow.keras.callbacks import EarlyStopping\n",
    "from sklearn.metrics import classification_report\n",
    "from sklearn.model_selection import train_test_split\n",
    "import numpy as np\n",
    "\n",
    "\n",
    "def reshape_for_lstm(X):\n",
    "    return X.reshape((X.shape[0], 64, 64 * 3))  # 64x64x3 → time_steps x features\n",
    "\n",
    "X_lstm = reshape_for_lstm(X)\n",
    "\n",
    "\n",
    "X_train_lstm, X_temp_lstm, y_train_lstm, y_temp_lstm = train_test_split(X_lstm, y, test_size=0.3, stratify=y, random_state=42)\n",
    "X_val_lstm, X_test_lstm, y_val_lstm, y_test_lstm = train_test_split(X_temp_lstm, y_temp_lstm, test_size=0.5, stratify=y_temp_lstm, random_state=42)\n",
    "\n",
    "print(f\"LSTM Input Shapes → Train: {X_train_lstm.shape}, Val: {X_val_lstm.shape}, Test: {X_test_lstm.shape}\")\n",
    "\n",
    "\n",
    "lstm_audio_model = Sequential([\n",
    "    LSTM(128, return_sequences=True, input_shape=(64, 192)),\n",
    "    Dropout(0.3),\n",
    "    LSTM(64),\n",
    "    Dropout(0.3),\n",
    "    Dense(64, activation='relu'),\n",
    "    Dense(2, activation='softmax')\n",
    "])\n",
    "\n",
    "lstm_audio_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])\n",
    "\n",
    "\n",
    "history_lstm = lstm_audio_model.fit(\n",
    "    X_train_lstm, y_train_lstm,\n",
    "    epochs=15,\n",
    "    batch_size=32,\n",
    "    validation_data=(X_val_lstm, y_val_lstm),\n",
    "    callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],\n",
    "    verbose=1\n",
    ")\n",
    "\n",
    "\n",
    "lstm_audio_model.save(\"lstm_audio_model.h5\")\n",
    "\n",
    "\n",
    "y_pred_lstm = np.argmax(lstm_audio_model.predict(X_test_lstm), axis=1)\n",
    "y_true_lstm = np.argmax(y_test_lstm, axis=1)\n",
    "\n",
    "print(\"\\n LSTM Audio Model Performance:\")\n",
    "print(classification_report(y_true_lstm, y_pred_lstm, digits=2))\n"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python [conda env:deepfake_env]",
   "language": "python",
   "name": "conda-env-deepfake_env-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.9.18"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
