// SPDX-License-Identifier: GPL-3.0-or-later
//! DXBC container, LLVM bitstream and module-summary tests.
//!
//! All inputs are synthesised in-test with the crate's own bitstream writer;
//! no third-party binaries are used (`CONTRIBUTING.md` §7).

use prism_frontend::dxil::bitstream::{parse_bitcode, parse_stream, AbbrevOp};
use prism_frontend::dxil::bitwriter::BitWriter;
use prism_frontend::dxil::container::{parse_container, ShaderKind};
use prism_frontend::dxil::module::{block_id, summarize, TypeDesc};
use prism_frontend::dxil::{read_container, DxilError};

fn chars(s: &str) -> Vec<u64> {
    s.bytes().map(u64::from).collect()
}

/// A small but structurally faithful DXIL-style module:
/// identification, triple, a type table, one definition, one `dx.op` declaration
/// and a value symbol table, using BLOCKINFO, local abbreviations, char6 and arrays.
fn sample_module() -> Vec<u8> {
    let mut w = BitWriter::with_bitcode_magic();

    // IDENTIFICATION_BLOCK with a char6-array abbreviation for the producer string.
    w.enter_block(block_id::IDENTIFICATION, 5);
    let ident = [AbbrevOp::Literal(1), AbbrevOp::Array, AbbrevOp::Char6];
    w.define_abbrev(&ident);
    w.abbrev_record(
        4,
        &ident,
        &[
            1,
            u64::from(b'L'),
            u64::from(b'L'),
            u64::from(b'V'),
            u64::from(b'M'),
            u64::from(b'.'),
            u64::from(b'p'),
            u64::from(b'r'),
            u64::from(b'i'),
            u64::from(b's'),
            u64::from(b'm'),
        ],
        None,
    );
    w.record(2, &[0]); // EPOCH
    w.end_block();

    w.enter_block(block_id::MODULE, 3);
    // BLOCKINFO: give VALUE_SYMTAB an abbreviation (8-bit array entries).
    w.enter_block(0, 2);
    w.record(1, &[u64::from(block_id::VALUE_SYMTAB)]); // SETBID
    w.define_abbrev(&[
        AbbrevOp::Fixed(3),
        AbbrevOp::Vbr(8),
        AbbrevOp::Array,
        AbbrevOp::Fixed(8),
    ]);
    w.end_block();

    w.record(1, &[1]); // VERSION
    w.record(2, &chars("dxil-ms-dx")); // TRIPLE
    w.record(3, &chars("e-m:e-p:32:32-i1:32")); // DATALAYOUT

    w.enter_block(block_id::TYPE_NEW, 4);
    w.record(1, &[5]); // NUMENTRY
    w.record(2, &[]); // 0: void
    w.record(7, &[32]); // 1: i32
    w.record(3, &[]); // 2: float
    w.record(21, &[0, 0]); // 3: void ()
    w.record(21, &[0, 2, 1, 1]); // 4: float (i32, i32)
    w.end_block();

    // FUNCTION records: [type, cc, isproto, linkage, ...]
    w.record(8, &[3, 0, 0, 0, 0, 0]); // value 0: define void @main()
    w.record(8, &[4, 0, 1, 0, 0, 0]); // value 1: declare float @dx.op.loadInput.f32(i32, i32)

    w.enter_block(block_id::FUNCTION, 4);
    w.record(1, &[1]); // DECLAREBLOCKS 1
    w.record(10, &[]); // RET void
    w.end_block();

    // VALUE_SYMTAB using the BLOCKINFO abbreviation (id 4) for both entries.
    let vst = [
        AbbrevOp::Fixed(3),
        AbbrevOp::Vbr(8),
        AbbrevOp::Array,
        AbbrevOp::Fixed(8),
    ];
    w.enter_block(block_id::VALUE_SYMTAB, 4);
    let mut e0 = vec![1, 0];
    e0.extend(chars("main"));
    w.abbrev_record(4, &vst, &e0, None);
    let mut e1 = vec![1, 1];
    e1.extend(chars("dx.op.loadInput.f32"));
    w.abbrev_record(4, &vst, &e1, None);
    w.end_block();

    // A blob-carrying record in a metadata block exercises blob alignment.
    let blob_abbrev = [AbbrevOp::Literal(35), AbbrevOp::Vbr(6), AbbrevOp::Blob];
    w.enter_block(block_id::METADATA, 4);
    w.define_abbrev(&blob_abbrev);
    w.abbrev_record(4, &blob_abbrev, &[35, 3], Some(b"\x01\x02\x03\x04\x05"));
    w.end_block();

    w.end_block(); // MODULE
    w.finish()
}

fn container_with(bitcode: &[u8], kind: u32) -> Vec<u8> {
    // DXIL part payload: program header (24 bytes) + bitcode.
    let mut part = Vec::new();
    part.extend_from_slice(&((kind << 16) | (6 << 4) | 5).to_le_bytes()); // ps_6_5
    let total = 24 + bitcode.len();
    part.extend_from_slice(&u32::try_from(total / 4).unwrap().to_le_bytes());
    part.extend_from_slice(b"DXIL");
    part.extend_from_slice(&0x0105u32.to_le_bytes());
    part.extend_from_slice(&16u32.to_le_bytes()); // bitcode offset from the DXIL magic
    part.extend_from_slice(&u32::try_from(bitcode.len()).unwrap().to_le_bytes());
    part.extend_from_slice(bitcode);

    let parts: [(&[u8; 4], Vec<u8>); 2] = [(b"SFI0", vec![0; 8]), (b"DXIL", part)];
    let header = 32 + 4 * parts.len();
    let mut offsets = Vec::new();
    let mut body = Vec::new();
    for (cc, data) in &parts {
        offsets.push(u32::try_from(header + body.len()).unwrap());
        body.extend_from_slice(*cc);
        body.extend_from_slice(&u32::try_from(data.len()).unwrap().to_le_bytes());
        body.extend_from_slice(data);
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&u32::try_from(header + body.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&u32::try_from(parts.len()).unwrap().to_le_bytes());
    for o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}

#[test]
fn bitstream_round_trip_and_summary() {
    let bc = sample_module();
    let stream = parse_bitcode(&bc).expect("parses");
    let s = summarize(&stream).expect("summary");
    assert_eq!(s.producer.as_deref(), Some("LLVM.prism"));
    assert_eq!(s.triple.as_deref(), Some("dxil-ms-dx"));
    assert_eq!(s.version, Some(1));
    assert_eq!(s.types[1], TypeDesc::Int(32));
    assert_eq!(s.type_name(4), "float (i32, i32)");
    assert_eq!(s.functions.len(), 2);
    assert_eq!(s.functions[0].name.as_deref(), Some("main"));
    assert!(!s.functions[0].is_proto && s.functions[1].is_proto);
    assert_eq!(s.dx_ops(), ["dx.op.loadInput.f32"]);
    assert_eq!(s.bodies.len(), 1);
    assert_eq!((s.bodies[0].blocks, s.bodies[0].instructions), (1, 1));
    let md = stream
        .top(block_id::MODULE)
        .next()
        .unwrap()
        .children(block_id::METADATA)
        .next()
        .unwrap();
    assert_eq!(
        md.records[0].blob.as_deref(),
        Some(&b"\x01\x02\x03\x04\x05"[..])
    );
    assert!(s
        .report()
        .contains("declare @dx.op.loadInput.f32 : float (i32, i32)"));
}

#[test]
fn dxbc_container_is_read() {
    let file = container_with(&sample_module(), 0);
    let c = parse_container(&file).unwrap();
    assert_eq!(
        c.parts
            .iter()
            .map(prism_frontend::dxil::container::Part::name)
            .collect::<Vec<_>>(),
        ["SFI0", "DXIL"]
    );
    let shader = read_container(&file).unwrap();
    assert_eq!(shader.kind, ShaderKind::Pixel);
    assert_eq!(shader.shader_model, (6, 5));
    assert_eq!(shader.module.functions.len(), 2);
}

#[test]
fn malformed_containers_are_rejected() {
    let good = container_with(&sample_module(), 5);
    // Declared size larger than the file.
    let mut bad = good.clone();
    bad[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(read_container(&bad), Err(DxilError::Container(_))));
    // Absurd part count.
    let mut bad = good.clone();
    bad[28..32].copy_from_slice(&100_000u32.to_le_bytes());
    assert!(read_container(&bad).is_err());
    // Part offset pointing outside the file.
    let mut bad = good.clone();
    bad[32..36].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    assert!(read_container(&bad).is_err());
    // Missing DXIL part.
    let mut bad = good;
    let pos = bad.windows(4).rposition(|w| w == b"DXIL").unwrap();
    let part_cc = bad.windows(4).position(|w| w == b"DXIL").unwrap();
    assert!(part_cc < pos);
    bad[part_cc..part_cc + 4].copy_from_slice(b"XXXX");
    assert!(matches!(read_container(&bad), Err(DxilError::NoDxilPart)));
}

#[test]
fn malformed_bitstreams_are_rejected() {
    // Wrong magic.
    assert!(parse_bitcode(b"BC\x00\x00").is_err());
    // Block whose declared length exceeds the data.
    let mut w = BitWriter::new();
    w.enter_block(8, 3);
    w.end_block();
    let mut bytes = w.finish();
    bytes[4..8].copy_from_slice(&1000u32.to_le_bytes());
    assert!(parse_stream(&bytes).is_err());
    // Use of an undefined abbreviation id.
    let mut w = BitWriter::new();
    w.enter_block(8, 3);
    w.emit(5, 3);
    w.end_block();
    assert!(parse_stream(&w.finish()).is_err());
}

fn rng(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[test]
fn mutated_inputs_never_panic() {
    let bc = sample_module();
    let file = container_with(&bc, 0);
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..3_000 {
        let mut b = if rng(&mut state) % 2 == 0 {
            bc.clone()
        } else {
            file.clone()
        };
        for _ in 0..1 + rng(&mut state) % 8 {
            let i = usize::try_from(rng(&mut state) % u64::try_from(b.len()).unwrap()).unwrap();
            b[i] ^= u8::try_from(rng(&mut state) & 0xFF).unwrap().max(1);
        }
        let _ = parse_bitcode(&b).map(|s| summarize(&s));
        let _ = read_container(&b);
    }
}
