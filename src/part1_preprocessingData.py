import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.preprocessing import StandardScaler


CATEGORICAL_FEATURE_COLUMNS = [
    "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2",
    "P_emaildomain", "R_emaildomain",
    "DeviceType", "DeviceInfo",
    *["M" + str(i) for i in range(1, 10)],
    *["id_" + str(i) for i in range(12, 39)],
]

NUMERICAL_FEATURE_COLUMNS = [
    "TransactionID", "TransactionDT", "TransactionAmt", "isFraud", "dist1", "dist2",
    *["C" + str(i) for i in range(1, 15)],
    *["D" + str(i) for i in range(1, 16)],
    *["V" + str(i) for i in range(1, 340)],
    *["id_0" + str(i) for i in range(1, 10)],
    *["id_" + str(i) for i in range(10, 12)],
]

class FeaturePipeline:
    def __init__(self, categorical_columns=None, numerical_columns=None, missing_threshold=0.8):
        self.categorical_columns = categorical_columns or CATEGORICAL_FEATURE_COLUMNS
        self.numerical_columns = numerical_columns or NUMERICAL_FEATURE_COLUMNS
        self.missing_threshold = missing_threshold

        self.label_col = "isFraud"
        self.time_col = "TransactionDT"
        self.transaction_node_col = ["TransactionID"]
        self.card_node_col = ["card1", "card2", "card3", "card4", "card5", "card6"]
        self.email_node_col = ["P_emaildomain", "R_emaildomain"]
        self.address_node_col = ["addr1", "addr2"]

        self.columns_to_keep = None
        self.categorical_columns_to_keep = None
        self.numerical_columns_to_keep = None

        self.non_nodes_categorical_columns = None
        self.non_nodes_numerical_columns = None
        self.time_feature_columns = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_night", "is_weekend"]

        self.categorical_frequency_table = {}
        self.numerical_impute_value = None
        self.scaler = None

        self.transaction_data_nodes = None
        self.cards_data_nodes = None
        self.email_data_nodes = None
        self.address_data_nodes = None

        self.transaction_time = None
        self.transaction_node_features = None
        self.complete_processed_dataframe = None
        self.final_transaction_feature_columns = None


    def _get_existing_columns(self, dataframe, columns):
        return [col for col in columns if col in dataframe.columns]


    def _get_columns_to_keep(self, dataframe, columns):
        existing_columns = self._get_existing_columns(dataframe, columns)
        missing_rate = dataframe[existing_columns].isnull().mean()
        return missing_rate[missing_rate < self.missing_threshold].index.tolist()


    def _get_non_node_columns(self, columns):
        node_related = (
            self.transaction_node_col
            + self.card_node_col
            + self.email_node_col
            + self.address_node_col
            + [self.label_col]
        )
        return [col for col in columns if col not in node_related]


    def _add_aggregated_card_node(self, dataframe):
        available_cols = self._get_existing_columns(dataframe, self.card_node_col)
        card_strings = dataframe[available_cols].fillna("unknown").astype(str)
        dataframe["CardID"] = card_strings.agg("_".join, axis=1)
        dataframe["CardID_encoded"] = pd.factorize(dataframe["CardID"])[0]

        self.cards_data_nodes = (
            dataframe[["CardID_encoded", "CardID"]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        return dataframe


    def _add_aggregated_email_node(self, dataframe):
        available_cols = self._get_existing_columns(dataframe, self.email_node_col)
        email_strings = dataframe[available_cols].fillna("unknown").astype(str)
        dataframe["Emails"] = email_strings.agg("_".join, axis=1)
        dataframe["Email_encoded"] = pd.factorize(dataframe["Emails"])[0]

        self.email_data_nodes = (
            dataframe[["Email_encoded", "Emails"]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        return dataframe


    def _add_aggregated_address_node(self, dataframe):
        available_cols = self._get_existing_columns(dataframe, self.address_node_col)
        address_strings = dataframe[available_cols].fillna("unknown").astype(str)
        dataframe["Address"] = address_strings.agg("_".join, axis=1)
        dataframe["Address_encoded"] = pd.factorize(dataframe["Address"])[0]

        self.address_data_nodes = (
            dataframe[["Address_encoded", "Address"]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        return dataframe


    def _add_time_columns(self, dataframe):
        if self.time_col not in dataframe.columns:
            raise ValueError(f"{self.time_col} is missing from input dataframe.")

        self.transaction_time = dataframe[self.time_col].copy()

        time_values = dataframe[self.time_col].values
        hour = (time_values / 3600) % 24
        dow = ((time_values / 3600) // 24) % 7

        dataframe["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        dataframe["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        dataframe["dow_sin"] = np.sin(2 * np.pi * dow / 7)
        dataframe["dow_cos"] = np.cos(2 * np.pi * dow / 7)
        dataframe["is_night"] = ((hour < 6) | (hour >= 22)).astype(float)
        dataframe["is_weekend"] = np.isin(dow, [0, 6]).astype(float)

        return dataframe


    def fit(self, transaction_data):
        self.numerical_columns_to_keep = self._get_columns_to_keep(transaction_data, self.numerical_columns)
        self.categorical_columns_to_keep = self._get_columns_to_keep(transaction_data, self.categorical_columns)
        self.columns_to_keep = self.numerical_columns_to_keep + self.categorical_columns_to_keep

        df = transaction_data.loc[:, self.columns_to_keep].copy()

        self.non_nodes_numerical_columns = self._get_non_node_columns(self.numerical_columns_to_keep)
        self.non_nodes_categorical_columns = self._get_non_node_columns(self.categorical_columns_to_keep)

        self.transaction_data_nodes = df[["TransactionID"]].drop_duplicates().reset_index(drop=True)

        df = self._add_aggregated_card_node(df)
        df = self._add_aggregated_email_node(df)
        df = self._add_aggregated_address_node(df)
        df = self._add_time_columns(df)

        self.non_nodes_numerical_columns = self.non_nodes_numerical_columns + self.time_feature_columns

        for col in self.non_nodes_categorical_columns:
            if col in df.columns:
                df[col] = df[col].fillna("missing").astype(str)
                freq = df[col].value_counts(normalize=True)
                self.categorical_frequency_table[col] = freq
                df[f"{col}_freq"] = df[col].map(freq)
                df = df.drop(columns=[col])

        self.numerical_impute_value = df[self.non_nodes_numerical_columns].median()
        df[self.non_nodes_numerical_columns] = df[self.non_nodes_numerical_columns].fillna(self.numerical_impute_value)

        self.scaler = StandardScaler()
        scaled_numerical = self.scaler.fit_transform(
            df[self.non_nodes_numerical_columns].astype(np.float32)
        )

        transaction_node_features = pd.DataFrame(
            scaled_numerical,
            columns=self.non_nodes_numerical_columns,
            index=df.index,
        )

        for col in self.non_nodes_categorical_columns:
            freq_col = f"{col}_freq"
            if freq_col in df.columns:
                transaction_node_features[freq_col] = df[freq_col].values

        self.final_transaction_feature_columns = transaction_node_features.columns.tolist()
        self.transaction_node_features = transaction_node_features.copy()
        self.complete_processed_dataframe = df

        return self

    def transform(self, transaction_data):
        if self.columns_to_keep is None or self.scaler is None:
            raise ValueError("FeaturePipeline must be fitted before calling transform().")

        df = transaction_data.copy()

        for col in self.columns_to_keep:
            if col not in df.columns:
                df[col] = np.nan

        df = df[self.columns_to_keep].copy()

        df = self._add_aggregated_card_node(df)
        df = self._add_aggregated_email_node(df)
        df = self._add_aggregated_address_node(df)
        df = self._add_time_columns(df)

        for col in self.non_nodes_categorical_columns:
            if col not in df.columns:
                df[col] = "missing"
            df[col] = df[col].fillna("missing").astype(str)

            freq_table = self.categorical_frequency_table.get(col, {})
            df[f"{col}_freq"] = df[col].map(freq_table).fillna(0.0)
            df = df.drop(columns=[col])

        for col in self.non_nodes_numerical_columns:
            if col not in df.columns:
                df[col] = np.nan

        df[self.non_nodes_numerical_columns] = df[self.non_nodes_numerical_columns].fillna(
            self.numerical_impute_value
        )

        scaled_numerical = self.scaler.transform(
            df[self.non_nodes_numerical_columns].astype(np.float32)
        )

        transaction_node_features = pd.DataFrame(
            scaled_numerical,
            columns=self.non_nodes_numerical_columns,
            index=df.index,
        )

        for col in self.non_nodes_categorical_columns:
            freq_col = f"{col}_freq"
            if freq_col in df.columns:
                transaction_node_features[freq_col] = df[freq_col].values
            else:
                transaction_node_features[freq_col] = 0.0

        transaction_node_features = transaction_node_features[self.final_transaction_feature_columns]

        self.transaction_node_features = transaction_node_features.copy()
        self.complete_processed_dataframe = df
        self.transaction_data_nodes = df[["TransactionID"]].drop_duplicates().reset_index(drop=True)

        return transaction_node_features

    def get_complete_dataframe(self):
        return self.complete_processed_dataframe

    def get_transaction_node_features(self):
        return self.transaction_node_features
