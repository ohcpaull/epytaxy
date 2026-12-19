"""
Small made-up data files for formats that have no sample file in the repository.

The layout is reverse-engineered from what the readers look up, so a test that
passes here shows that the reader is self-consistent. It does not prove that
the reader handles every real instrument file.
"""

import io
import zipfile

import imageio.v3 as iio
import numpy as np

AXES = (
    "Omega",
    "TwoTheta",
    "TwoThetaTheta",
    "TwoThetaOmega",
    "TwoThetaChi",
    "Chi",
    "Phi",
    "Z",
    "Alpha",
    "Beta",
)


def _conditions(scan_axis, start, stop, step, speed, positions, head, rsm):
    """The measurement-conditions XML stored next to each scan in a .rasx file."""
    units = {
        "Goniometer": "SmartLab",
        "AttachmentHead": head,
        "AttachmentStage": "Standard",
        "Detector": "HyPix3000",
        "DetectorMonochromator": "None",
        "ReceivingAttenuator": "Auto",
    }
    categories = "".join(
        f'<Category Name="{k}" SelectedUnit="{v}"/>' for k, v in units.items()
    )
    slits = "".join(f'<Axis Name="{n}" Unit="mm"/>' for n in ("IS", "RS1", "RS2"))
    axes = "".join(
        f'<Axis Name="{n}" Unit="deg" Offset="0" Position="{positions.get(n, 0.0)}" '
        'State="Fixed" Resolution="0.0001"/>'
        for n in (*AXES, *(p for p in positions if p not in AXES))
    )
    rsm_xml = ""
    if rsm:
        rsm_xml = (
            "<RSM><ScanIsRelative>false</ScanIsRelative>"
            "<StepIsRelative>true</StepIsRelative>"
            f"<ScanAxisStart>{start}</ScanAxisStart><ScanAxisStop>{stop}</ScanAxisStop>"
            f"<ScanAxisStep>{step}</ScanAxisStep><StepAxisName>Omega</StepAxisName>"
            "<StepAxisStart>0</StepAxisStart><StepAxisStop>1</StepAxisStop>"
            "<StepAxisStep>0.1</StepAxisStep><TwoThetaOrigin>0</TwoThetaOrigin>"
            "<OmegaOrigin>0</OmegaOrigin><ChiOrigin>0</ChiOrigin>"
            "<PhiOrigin>0</PhiOrigin><TwoThetaChiOrigin>0</TwoThetaChiOrigin></RSM>"
        )
    return (
        "<MeasurementConditions>"
        "<General><SampleName>sample</SampleName><Comment>a comment</Comment>"
        "<PackageName>package</PackageName><PartName>part</PartName>"
        f"<DataType>{'RAS_3DE_RSM' if rsm else 'RAS_2D'}</DataType></General>"
        f"<Scan><AxisName>{scan_axis}</AxisName><Mode>Continuous</Mode>"
        f"<Start>{start}</Start><Stop>{stop}</Stop><Step>{step}</Step>"
        f"<Resolution>0.0001</Resolution><Speed>{speed}</Speed>"
        "<SpeedUnit>deg/min</SpeedUnit><PositionUnit>deg</PositionUnit>"
        "<IntensityUnit>counts</IntensityUnit>"
        "<StartTime>2024-01-02T03:04:05Z</StartTime>"
        "<EndTime>2024-01-02T04:05:06Z</EndTime>"
        "<UnequalySpaced>False</UnequalySpaced></Scan>"
        "<Generator><WavelengthKalpha1>1.540593</WavelengthKalpha1></Generator>"
        f"<Hardware>{categories}{slits}</Hardware><Axes>{axes}</Axes>"
        f"{rsm_xml}</MeasurementConditions>"
    )


def write_rasx(
    path,
    intensities,
    start,
    step,
    omegas=None,
    scan_axis="TwoThetaOmega",
    speed=2.0,
    attenuation=1.0,
    positions=None,
    head="None",
):
    """
    Write a .rasx file with one scan per row of `intensities`.

    Passing `omegas` (one start angle per scan) marks it as a reciprocal space map.
    """
    intensities = np.atleast_2d(intensities)
    x = start + step * np.arange(intensities.shape[1])
    root = "<Root>"
    with zipfile.ZipFile(path, "w") as zf:
        for i, row in enumerate(intensities):
            pos = dict(positions or {})
            if omegas is not None:
                pos["Omega"] = omegas[i]
            root += (
                f'<Data{i} Type="Profile"><ContentHashList Name="Profile{i}.txt"/>'
                f'<ContentHashList Name="MesurementConditions{i}.xml"/></Data{i}>'
            )
            zf.writestr(
                f"Data{i}/Profile{i}.txt",
                "".join(f"{a}\t{b}\t{attenuation}\n" for a, b in zip(x, row)),
            )
            zf.writestr(
                f"Data{i}/MesurementConditions{i}.xml",
                _conditions(
                    scan_axis, x[0], x[-1], step, speed, pos, head, omegas is not None
                ),
            )
        zf.writestr("root.xml", root + "</Root>")
    return str(path)


def write_rasx_map(path, points):
    """Write a .rasx sample-image file with sampling points at `points` (x, y in mm)."""
    info = {
        "Date": "2024-01-02T03:04:05",
        "PixelSizeXmm": 0.1,
        "PixelSizeYmm": 0.1,
        "CenterX": 0,
        "CenterY": 0,
        "CenterXInPixels": 10,
        "CenterYInPixels": 8,
        "CenterXOffsetInPixels": 0,
        "CenterYOffsetInPixels": 0,
        "LensRatio": "x1",
        "Index": 0,
        "Brightness": 0.5,
    }
    sampling = "".join(
        f"<SamplingPoint><Xmm>{x}</Xmm><Ymm>{y}</Ymm><Zmm>0</Zmm>"
        f"<IsExecute>{'true' if i else 'False'}</IsExecute><Phi>0</Phi>"
        f"<Comment>p{i}</Comment><OrderInList>{i}</OrderInList></SamplingPoint>"
        for i, (x, y) in enumerate(points)
    )
    image = io.BytesIO()
    iio.imwrite(image, np.zeros((16, 20, 3), dtype=np.uint8), extension=".png")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "root.xml",
            '<Root><Data0 Type="SampleImage"><ContentHashList Name="SampleImage0.xml"/>'
            "</Data0></Root>",
        )
        zf.writestr(
            "Data0/SampleImage0.xml",
            "<SampleImage>"
            + "".join(f"<{k}>{v}</{k}>" for k, v in info.items())
            + f"<SamplingPoints>{sampling}</SamplingPoints></SampleImage>",
        )
        zf.writestr("Data0/Image0.png", image.getvalue())
    return str(path)


def write_rsm_text(path, omega, two_theta, data, axes=("Omega", "TwoTheta"), origin=0):
    """Write the ASCII map format; `data` has one row per `two_theta` value."""
    lines = [
        "# 2D map\n",
        f"# axis type : {axes[0]} {axes[1]}\n",
        f"# number of data : {len(omega)} {len(two_theta)}\n",
        f"# gonio origin : {origin} 0\n",
        "# sample : test\n",
    ]
    for i, tt in enumerate(two_theta):
        for j, om in enumerate(omega):
            lines.append(f"{om - origin}\t{tt}\t{data[i][j]}\t\n")
    with open(path, "w") as f:
        f.writelines(lines)
    return str(path)


def write_brml(path, two_theta, omega, counts):
    """Write a Bruker .brml file holding a single 2theta-omega scan."""

    def axis(name, axis_id, values):
        return (
            f'<ScanAxisInfo AxisId="{axis_id}" VisibleName="{name}">'
            f"<Start>{values[0]}</Start><Stop>{values[-1]}</Stop>"
            f"<Increment>{values[1] - values[0]}</Increment></ScanAxisInfo>"
        )

    data = "".join(
        f"<Datum>1,1,{a},{b},{c}</Datum>" for a, b, c in zip(two_theta, omega, counts)
    )
    xml = (
        "<RawData><TimeStampStarted>t0</TimeStampStarted>"
        "<TimeStampEnded>t1</TimeStampEnded>"
        "<FixedInformation><Drives>"
        '<InfoData LogicName="Phi"><Position Value="12.5"/></InfoData>'
        "</Drives></FixedInformation><DataRoutes><DataRoute><ScanInformation><ScanAxes>"
        f"{axis('2Theta', 'TwoTheta', two_theta)}{axis('Omega', 'Theta', omega)}"
        f"</ScanAxes></ScanInformation>{data}</DataRoute></DataRoutes></RawData>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Experiment0/RawData0.xml", xml)
    return str(path)
