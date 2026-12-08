import json
import re
from pathlib import Path

import cv2
import numpy as np

from klatki import DANE, etykieta, odczytaj, zapisz


STARE_DANE = Path(r"E:\Magisterka\dataset_v2")
WZORCE = Path(r"E:\Magisterka\trim\wzorce")


def stare_klatki(zbior):
    return [plik for plik in sorted((STARE_DANE / "images" / zbior).glob("*.jpg"))
            if etykieta(plik, STARE_DANE).is_file()]


def nowe_klatki(zbior):
    return [plik for plik in sorted((DANE / "images" / zbior).glob("*/*.jpg"))
            if etykieta(plik).is_file()]


def konfiguracja(folder, nazwa, train, val, test):
    for zbior, klatki in ((f"train_{nazwa}", train), ("val", val), ("test", test)):
        (folder / f"{zbior}.txt").write_text(
            "\n".join(plik.as_posix() for plik in klatki) + "\n", encoding="utf-8"
        )
    yaml = folder / f"{nazwa}.yaml"
    yaml.write_text(
        f"path: {json.dumps(folder.as_posix(), ensure_ascii=False)}\n"
        f"train: train_{nazwa}.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: znak\n",
        encoding="utf-8",
    )
    return yaml


def wczytaj_wzorce():
    grafiki = []
    kod = r"^[ABCD]-\d+[a-z]?(?:[-_ ]|$)"
    for plik in sorted(WZORCE.rglob("*")):
        if plik.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        if not (re.match(kod, plik.stem, re.I) or re.fullmatch(kod, plik.parent.name, re.I)):
            continue
        grafika = odczytaj(plik, cv2.IMREAD_UNCHANGED)
        if grafika is not None and grafika.ndim == 3 and grafika.shape[2] in (3, 4):
            grafiki.append(grafika)
    if not grafiki:
        raise ValueError(f"Brak grafik w {WZORCE}")
    return grafiki


def sztuczne_klatki(folder, liczba, ile_tla):
    grafiki = wczytaj_wzorce()
    rng = np.random.default_rng(42)
    images, labels = folder / "images", folder / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    w, h = 640, 360
    pliki = []
    for i in range(liczba):
        # Losowa faktura tła, bez zdjęć z rzeczywistych nagrań.
        tlo = rng.integers(55, 190, (9, 16, 3), dtype=np.uint8)
        obraz = cv2.resize(tlo, (w, h))
        wiersze = []
        if i >= ile_tla:
            ile_znakow = int(rng.integers(1, 4))
            razem = rng.random() < 0.5
            x, y = int(rng.integers(30, w - 80)), int(rng.integers(20, h - 190))
            for j in range(ile_znakow):
                znak = grafiki[int(rng.integers(len(grafiki)))]
                zh, zw = znak.shape[:2]
                skala = int(rng.integers(11, 55)) / max(zh, zw)
                sw, sh = max(4, round(zw * skala)), max(4, round(zh * skala))
                znak = cv2.resize(znak, (sw, sh), interpolation=cv2.INTER_AREA)
                if not razem:
                    x = int(rng.integers(10 + j * 200, 145 + j * 200))
                    y = int(rng.integers(20, h - 70))
                fragment = obraz[y:y+sh, x:x+sw]
                if znak.shape[2] == 4:
                    alfa = znak[:, :, 3:4] / 255.0
                    fragment[:] = alfa * znak[:, :, :3] + (1 - alfa) * fragment
                else:
                    fragment[:] = znak
                wiersze.append(f"0 {(x+sw/2)/w:.6f} {(y+sh/2)/h:.6f} {sw/w:.6f} {sh/h:.6f}")
                y += sh + 3
        plik = images / f"{i:04d}.jpg"
        zapisz(plik, obraz)
        (labels / f"{i:04d}.txt").write_text("\n".join(wiersze), encoding="utf-8")
        pliki.append(plik)
    return pliki


def przygotuj(folder):
    nowe = nowe_klatki("train")
    val = nowe_klatki("val")
    test = stare_klatki("test")
    val_filmy = {p.parent.name for p in val}
    test_filmy = {p.stem.rsplit("_", 1)[0] for p in test}
    nowe_filmy = {p.parent.name for p in nowe}
    if nowe_filmy & (val_filmy | test_filmy) or val_filmy & test_filmy:
        raise ValueError("Użyj osobnych filmów do treningu, walidacji i testu.")

    # Jeśli film oznaczono ponownie, wybieramy nowe ramki zamiast starych.
    pomijane = nowe_filmy | val_filmy | test_filmy
    stare = [p for p in stare_klatki("train") if p.stem.rsplit("_", 1)[0] not in pomijane]
    realne = nowe + stare
    if not realne or not val or not test:
        raise ValueError("Brakuje oznaczonych klatek do treningu, walidacji albo testu.")

    ile_tla = sum(not etykieta(p, DANE if p in nowe else STARE_DANE).stat().st_size for p in realne)
    czyste = sztuczne_klatki(folder / "sztuczne", len(realne), ile_tla)
    print(f"Trening: {len(realne)} klatek rzeczywistych i {len(czyste)} sztucznych.")
    print(f"Wspólne dane: {len(val)} klatek walidacyjnych i {len(test)} testowych.")
    return (konfiguracja(folder, "realne", realne, val, test),
            konfiguracja(folder, "czyste", czyste, val, test))
