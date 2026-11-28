import 'package:flutter/material.dart';

import 'api.dart';
import 'dashboard.dart';

void main() {
  runApp(BtcForecastApp(api: HttpApiClient()));
}

class BtcForecastApp extends StatelessWidget {
  final ApiClient api;
  final Duration refreshEvery;

  const BtcForecastApp({super.key, required this.api, this.refreshEvery = const Duration(seconds: 60)});

  @override
  Widget build(BuildContext context) {
    final scheme = ColorScheme.fromSeed(
      seedColor: const Color(0xFFF7931A),
      brightness: Brightness.dark,
      surface: const Color(0xFF161A22),
    );
    return MaterialApp(
      title: 'BTC Forecast',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: scheme,
        useMaterial3: true,
        scaffoldBackgroundColor: const Color(0xFF0F1115),
        appBarTheme: const AppBarTheme(backgroundColor: Color(0xFF0F1115), elevation: 0),
        cardTheme: const CardThemeData(color: Color(0xFF161A22), elevation: 0, margin: EdgeInsets.zero),
      ),
      home: DashboardPage(api: api, refreshEvery: refreshEvery),
    );
  }
}
