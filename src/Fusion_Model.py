{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "3dfe444c-bcb0-4e02-ab26-3ca9e1f27520",
   "metadata": {},
   "outputs": [],
   "source": [
    "import tensorflow as tf\n",
    "from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, Flatten, Dense,\n",
    "                                     Dropout, TimeDistributed, LSTM, GlobalAveragePooling2D,\n",
    "                                     Concatenate)\n",
    "from tensorflow.keras.models import Model\n",
    "from tensorflow.keras.optimizers import Adam\n",
    "\n",
    "\n",
    "video_input = Input(shape=(60, 64, 64, 3), name=\"video_input\")\n",
    "xv = TimeDistributed(Conv2D(32, (3,3), activation='relu'))(video_input)\n",
    "xv = TimeDistributed(MaxPooling2D((2,2)))(xv)\n",
    "xv = TimeDistributed(Conv2D(64, (3,3), activation='relu'))(xv)\n",
    "xv = TimeDistributed(MaxPooling2D((2,2)))(xv)\n",
    "xv = TimeDistributed(Flatten())(xv)\n",
    "xv = LSTM(64)(xv)\n",
    "\n",
    "\n",
    "audio_input = Input(shape=(64, 64, 3), name=\"audio_input\")\n",
    "xa = Conv2D(32, (3,3), activation='relu')(audio_input)\n",
    "xa = MaxPooling2D((2,2))(xa)\n",
    "xa = Conv2D(64, (3,3), activation='relu')(xa)\n",
    "xa = MaxPooling2D((2,2))(xa)\n",
    "xa = Flatten()(xa)\n",
    "\n",
    "\n",
    "combined = Concatenate()([xv, xa])\n",
    "z = Dense(128, activation='relu')(combined)\n",
    "z = Dropout(0.5)(z)\n",
    "z = Dense(64, activation='relu')(z)\n",
    "output = Dense(2, activation='softmax')(z)\n",
    "\n",
    "\n",
    "fusion_model = Model(inputs=[video_input, audio_input], outputs=output)\n",
    "fusion_model.compile(optimizer=Adam(1e-4), loss='categorical_crossentropy', metrics=['accuracy'])\n",
    "fusion_model.summary()\n",
    "\n",
    "\n",
    "history = fusion_model.fit(\n",
    "    [Xv_train, Xa_train], y_train_f,\n",
    "    validation_data=([Xv_val, Xa_val], y_val_f),\n",
    "    epochs=10,\n",
    "    batch_size=16\n",
    ")\n",
    "fusion_model.save(\"fusion_cnn_Lstm_model.h5\")"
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
