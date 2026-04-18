{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "a5e10d83-8697-4d20-9d36-4cf413982cdb",
   "metadata": {},
   "outputs": [],
   "source": [
    "from tensorflow.keras.models import Sequential\n",
    "from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization\n",
    "from tensorflow.keras.optimizers import Adam\n",
    "from sklearn.metrics import classification_report\n",
    "\n",
    "\n",
    "def extract_middle_frame(X):\n",
    "    middle_index = X.shape[1] // 2\n",
    "    return X[:, middle_index]\n",
    "\n",
    "X_train_cnn = extract_middle_frame(X_train)\n",
    "X_val_cnn = extract_middle_frame(X_val)\n",
    "X_test_cnn = extract_middle_frame(X_test)\n",
    "\n",
    "\n",
    "cnn_model = Sequential([\n",
    "    Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),\n",
    "    MaxPooling2D((2, 2)),\n",
    "    BatchNormalization(),\n",
    "\n",
    "    Conv2D(64, (3, 3), activation='relu'),\n",
    "    MaxPooling2D((2, 2)),\n",
    "    BatchNormalization(),\n",
    "\n",
    "    Flatten(),\n",
    "    Dense(64, activation='relu'),\n",
    "    Dropout(0.5),\n",
    "    Dense(2, activation='softmax')\n",
    "])\n",
    "\n",
    "cnn_model.compile(optimizer=Adam(1e-4), loss='categorical_crossentropy', metrics=['accuracy'])\n",
    "cnn_model.summary()\n",
    "\n",
    "cnn_model.fit(\n",
    "    X_train_cnn, y_train,\n",
    "    validation_data=(X_val_cnn, y_val),\n",
    "    epochs=20,\n",
    "    batch_size=16,\n",
    "    verbose=1\n",
    ")\n",
    "cnn_model.save('cnn_video_model.h5')\n",
    "\n",
    "\n",
    "y_pred_cnn = cnn_model.predict(X_test_cnn)\n",
    "print(\"CNN Model Performance:\")\n",
    "print(classification_report(y_test.argmax(axis=1), y_pred_cnn.argmax(axis=1)))\n"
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
