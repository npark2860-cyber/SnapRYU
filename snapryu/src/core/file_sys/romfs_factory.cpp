// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <memory>
#include "common/assert.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "common/settings.h"
#include "core/file_sys/common_funcs.h"
#include "core/file_sys/content_archive.h"
#include "core/file_sys/nca_metadata.h"
#include "core/file_sys/patch_manager.h"
#include "core/file_sys/registered_cache.h"
#include "core/file_sys/romfs_factory.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/loader/loader.h"
#include "core/loader/nup.h"

namespace FileSys {

RomFSFactory::RomFSFactory(Loader::AppLoader& app_loader, ContentProvider& provider,
                           Service::FileSystem::FileSystemController& controller)
    : content_provider{provider}, filesystem_controller{controller} {
    // Load the RomFS from the app
    if (app_loader.ReadRomFS(file) != Loader::ResultStatus::Success) {
        LOG_WARNING(Service_FS, "Unable to read base RomFS");
    }

    nup_boot = app_loader.GetFileType() == Loader::FileType::NUP;
    if (nup_boot) sibling_programs = static_cast<Loader::AppLoader_NUP&>(app_loader).SiblingProgramImages();
    updatable = app_loader.IsRomFSUpdatable();
}

RomFSFactory::~RomFSFactory() = default;

void RomFSFactory::SetPackedUpdate(VirtualFile update_raw_file) {
    packed_update_raw = std::move(update_raw_file);
}

VirtualFile RomFSFactory::OpenCurrentProcess(u64 current_process_title_id) const {
    if (!updatable) {
        return file;
    }

    const auto type = ContentRecordType::Program;
    const auto nca = content_provider.GetEntry(current_process_title_id, type);
    const PatchManager patch_manager{current_process_title_id, filesystem_controller,
                                     content_provider};
    return patch_manager.PatchRomFS(nca.get(), file, ContentRecordType::Program, packed_update_raw);
}

VirtualFile RomFSFactory::OpenPatchedRomFS(u64 title_id, ContentRecordType type) const {
    auto nca = content_provider.GetEntry(title_id, type);

    if (nca == nullptr) {
        return nullptr;
    }

    const PatchManager patch_manager{title_id, filesystem_controller, content_provider};

    return patch_manager.PatchRomFS(nca.get(), nca->GetRomFS(), type);
}

VirtualFile RomFSFactory::OpenPatchedRomFSWithProgramIndex(u64 title_id, u8 program_index,
                                                           ContentRecordType type) const {
    const auto res_title_id = GetBaseTitleIDWithProgramIndex(title_id, program_index);
    // A NUP container is never in the content provider, whichever core runs it
    // (a Switch 2 Edition built with a Switch 1 SDK runs on the Switch 1 core).
    const bool serve_loaded_romfs = nup_boot || Settings::CurrentProgramIsSwitch2();

    // A loader whose RomFS is final (not updatable: a NUP, which already includes its update, or an extracted
    // ExeFS/RomFS folder) is not in the content provider. The running program's own Program storage is that
    // RomFS, and must match OpenCurrentProcess even when another revision is installed.
    if (res_title_id == title_id && type == ContentRecordType::Program &&
        !updatable && file) {
        LOG_INFO(Loader, "Loaded program RomFS selected for index {} ({:016X})",
                 program_index, title_id);
        return file;
    }

    if (type == ContentRecordType::Program) {
        if (const auto it = sibling_programs.find(res_title_id); it != sibling_programs.end()) {
            LOG_INFO(Loader, "NUP indexed RomFS {:016X} from sibling package", res_title_id);
            return it->second;
        }
    }
    auto romfs = OpenPatchedRomFS(res_title_id, type);
    if (!romfs && nup_boot && program_index == 0 && res_title_id != title_id &&
        type == ContentRecordType::Program && (res_title_id >> 56) == 4) {
        const u64 original = (res_title_id & 0x00ffffffffffffffULL) | (1ULL << 56);
        romfs = OpenPatchedRomFS(original, type);
        if (romfs) LOG_INFO(Loader, "NUP index 0 uses original program {:016X}", original);
    }
    // bak90 (11-16, NPARK: the Xenoblade Nintendo Switch 2 Editions load forever): a Switch 2 Edition runs as program index 1 of its application
    // (0400453019AA8001, 0400E95004038001, 0400FF500E34A001) and asks for its own data with OpenDataStorageWithProgramIndex(1) (XCX DE 15:22 log:
    // "Could not open storage with program_index=1", then SetTerminateResult 2511-8191 and a userspace panic). A NUP container is not in the content
    // provider, so only index 0 fell back to the loader's RomFS; the program's own index (the title id asked is the running one) is that RomFS too
    const bool own = res_title_id == title_id;
    if (romfs == nullptr && (program_index == 0 || own) && !updatable && serve_loaded_romfs) {
        // Switch 2 / NUP: a NUP container is not in the content provider; use the loader's RomFS.
        LOG_INFO(Loader, "NUP: data storage of program index {} ({:016X}{}) served from the loaded program's RomFS", program_index,
                 res_title_id, own ? ", the running program" : "");
        return file;
    }
    if (romfs == nullptr && serve_loaded_romfs) {
        LOG_ERROR(Loader, "[RED] NUP: no data storage for program index {} ({:016X}; running {:016X}): another program of this application, not in the container",
                  program_index, res_title_id, title_id);
    }
    return romfs;
}

VirtualFile RomFSFactory::Open(u64 title_id, StorageId storage, ContentRecordType type) const {
    const std::shared_ptr<NCA> res = GetEntry(title_id, storage, type);
    if (res == nullptr) {
        return nullptr;
    }

    return res->GetRomFS();
}

std::shared_ptr<NCA> RomFSFactory::GetEntry(u64 title_id, StorageId storage,
                                            ContentRecordType type) const {
    switch (storage) {
    case StorageId::None:
        return content_provider.GetEntry(title_id, type);
    case StorageId::NandSystem:
        return filesystem_controller.GetSystemNANDContents()->GetEntry(title_id, type);
    case StorageId::NandUser:
        return filesystem_controller.GetUserNANDContents()->GetEntry(title_id, type);
    case StorageId::SdCard:
        return filesystem_controller.GetSDMCContents()->GetEntry(title_id, type);
    case StorageId::Host:
    case StorageId::GameCard:
    default:
        UNIMPLEMENTED_MSG("Unimplemented storage_id={:02X}", static_cast<u8>(storage));
        return nullptr;
    }
}

} // namespace FileSys
