# Spectral contract witnesses

Run with the optional Tarskian Python package installed:

    python verify/spectral_contract/witness.py

The script checks signed DFT indexing, half-spectrum multiplicities, exact rational projection, Parseval and dealiased coefficients. The 4,238 unsigned multiplication checks are replayed through Tarskian. The native Rust integration tests exercise actual transforms and the periodic solver; neither these finite tests nor the receipt establish general PDE regularity.
