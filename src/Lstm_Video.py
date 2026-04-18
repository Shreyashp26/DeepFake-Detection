{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "5e875220-8432-49d3-ac88-6be66fdcce83",
   "metadata": {},
   "outputs": [],
   "source": [
    "from tensorflow.keras.models import Sequential\n",
    "from tensorflow.keras.layers import LSTM, Dense, Dropout\n",
    "from tensorflow.keras.optimizers import Adam\n",
    "\n",
    "\n",
    "X_train_lstm = X_train.reshape(X_train.shape[0], 60, -1)\n",
    "X_val_lstm = X_val.reshape(X_val.shape[0], 60, -1)\n",
    "X_test_lstm = X_test.reshape(X_test.shape[0], 60, -1)\n",
    "\n",
    "\n",
    "lstm_model = Sequential([\n",
    "    LSTM(64, input_shape=(60, X_train_lstm.shape[2]), return_sequences=False),\n",
    "    Dropout(0.5),\n",
    "    Dense(2, activation='softmax')\n",
    "])\n",
    "\n",
    "lstm_model.compile(optimizer=Adam(1e-4), loss='categorical_crossentropy', metrics=['accuracy'])\n",
    "lstm_model.summary()\n",
    "\n",
    "\n",
    "lstm_model.fit(\n",
    "    X_train_lstm, y_train,\n",
    "    validation_data=(X_val_lstm, y_val),\n",
    "    epochs=20,\n",
    "    batch_size=16,\n",
    "    verbose=1\n",
    ")\n",
    "\n",
    "lstm_model.save(\"lstm_video_model.h5\")\n",
    "\n",
    "\n",
    "y_pred_lstm = lstm_model.predict(X_test_lstm)\n",
    "print(\"LSTM Model Performance:\")\n",
    "print(classification_report(y_test.argmax(axis=1), y_pred_lstm.argmax(axis=1)))\n"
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
